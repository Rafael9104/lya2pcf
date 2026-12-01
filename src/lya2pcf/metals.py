"""
    Computes the metal matrices using the deltas, one for each pair of
    absorbers in params.metal_pairs. Works the same way
    whether the extraction wrote one data*.npy file or many
    (delta_reader.py --split-number): pixels are always split across MPI
    ranks, and each rank loads only the files its own pixels and their
    neighbour buffer actually need -- see pixel_partition.py.
"""

import argparse
import os

import numpy as np
from mpi4py import MPI

from . import parameters as params
from .forest_class import quasar  # noqa: F401  (imported for its side effect: forest_class registers the legacy 'forest_class' module alias that older data*.npy files need to unpickle)
from . import pixel_partition
from . import mpi_devices


def check_redshifts(index, owned_pixels):
    """Fails if the forests lack the redshifts the metals need, as the ones extracted
    with older versions do. Peeks at one data file only."""
    peek_file = os.path.join(params.data_dir, 'data%d.npy' % index['pixel_file'][owned_pixels[0]])
    forest = next(iter(np.load(peek_file, allow_pickle=True).item().values()))[0]
    if not (np.all(getattr(forest, 'redshift', 0) > np.float64(0)) and getattr(forest, 'z_qso', 0) > 0):
        raise RuntimeError('The forests in ' + params.data_dir + ' do not have the redshifts of the pixels and '
            'of the quasar: they were extracted with an older version. Run the extraction again.')


def main():
    if not params.metal_pairs:
        raise SystemExit("No metals to compute: set 'metals' and 'metal_pairs' in parameters.yml.")

    comm = MPI.COMM_WORLD
    mpi_rank = comm.Get_rank()
    mpi_size = comm.Get_size()

    # Writing log files, one per mpi process
    os.makedirs(params.corr_dir, exist_ok=True)
    log_filename = os.path.join(params.corr_dir, 'thread_' + str(mpi_rank) + '_of_' + str(mpi_size) + '_metals.log')
    log_file = open(log_filename,"w+")

    if mpi_rank == 0:
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                description='Takes the data*.npy files and computes the metal matrices of the two point correlation function.')

        parser.add_argument('--excluded', type = float, default = params.reject_fraction, required = False,
                help = 'Fraction of forests pairs excluded from the computation. '
                'Defaults to reject_fraction in parameters.yml.')

        parser.add_argument('--partition-order', choices=['nest', 'ring'], default='nest', required=False,
                help='How the healpix pixels are ordered before being cut into one contiguous slice per MPI rank. '
                'nest gives compact regions, so a rank needs a smaller buffer of neighbouring pixels (much less GPU '
                'memory from 4 slices up on DR1); ring gives horizontal bands, which is better for only 2 slices.')

        parser.add_argument('--verbose', action = 'store_true', required = False,
                help = 'Quick test run: stops after the first two pixels of each rank (no timing statistics are printed).')

        args = parser.parse_args()
    else:
        args = None

    args = comm.bcast(args, root = 0)

    # Before pycuda is imported (it creates its context on import), so the device chosen
    # here is the one it gets.
    cuda_device = mpi_devices.assign_gpu(comm)
    print('worker', mpi_rank, 'will be using gpu number', cuda_device)
    from . import metals_procedures_pycuda as metals

    ####################################################################
    #  Splitting the pixels between the available mpi ranks, and       #
    #  figuring out which files (own pixels + neighbour buffer) this   #
    #  rank actually needs to load.                                    #
    ####################################################################

    index = pixel_partition.load_index(params.data_dir)
    owned_pixels = pixel_partition.assign_pixels(index['pixel_file'], mpi_size, mpi_rank, order=args.partition_order)
    angmax = 2*np.arcsin(0.5*params.rtmax/index['min_distance'])
    shape_hist = (params.numpix_rp, params.numpix_rt)
    total_bins = np.prod(shape_hist)

    print('Maximum angle between pairs of skewers that are used (rad):', angmax)
    print('Rank', mpi_rank, 'owns', len(owned_pixels), 'pixels.')
    log_file.write('\nThis rank owns ' + str(len(owned_pixels)) + ' pixels.')

    gpu = None
    if len(owned_pixels) > 0:
        buffer_pixels = pixel_partition.find_buffer_pixels(owned_pixels, angmax, set(index['pixel_file']))
        log_file.write('\nFound a buffer of ' + str(len(buffer_pixels)) + ' neighbouring pixels from other files.')

        check_redshifts(index, owned_pixels)

        # Streamed to the GPU one data file at a time; see streaming_upload.py.
        plan = pixel_partition.plan_rank_data(params.data_dir, index, owned_pixels, buffer_pixels)
        log_file.write('\nStreaming ' + str(plan.count_forests) + ' forests from ' + str(len(plan.files)) + ' data files to the GPU.')
        gpu = metals.MetalsGPU(plan, shape_hist, angmax, args.excluded)

        num_pixels_partial = len(owned_pixels)
        log_file.write('\nThis process computes ' + str(num_pixels_partial) + ' pixels, which go from ' +
            str(owned_pixels[0]) + ' to ' + str(owned_pixels[-1]))
        log_file.flush()

    else:
        log_file.write('\nNo pixels assigned to this rank; nothing to do.')
        print('Rank', mpi_rank, 'has no pixels to compute.')

    ###############################################################################
    # This is the core of the program, where the matrices are computed, one pair  #
    # of absorbers at a time. Every rank takes part in the reduction, even those  #
    # without pixels.                                                             #
    ###############################################################################
    results = {}
    for pair in params.metal_pairs:
        pair_name = '-'.join(pair)
        disto = np.zeros((total_bins, total_bins))
        # The five histograms of metals_per_pixel.
        histogram = np.zeros((5,) + shape_hist)

        if gpu is not None:
            log_file.write('\nPair of absorbers ' + pair_name)
            gpu.set_absorbers(*pair)

        for pixel_counter, pixel in enumerate(owned_pixels):
            if args.verbose and pixel_counter > 1:
                print('Exiting early due to --verbose option.')
                break

            log_file.write('\nComputing pixel ' + str(pixel) + ', completed ' + str(int(pixel_counter/num_pixels_partial*100)) + '%')
            log_file.flush()

            disto_pix, histogram_pix = gpu.metals_per_pixel(gpu.data[pixel])
            disto += disto_pix
            histogram += histogram_pix

        if mpi_size > 1:
            disto = comm.reduce(disto)
            histogram = comm.reduce(histogram)
        if mpi_rank == 0:
            # The bins without pairs have zero weight; their rows are left at zero.
            weight_A = histogram[0].reshape(total_bins, 1)
            results[pair_name] = np.divide(disto, weight_A, out = np.zeros_like(disto), where = weight_A != 0)
            results[pair_name + '-histogram'] = histogram

    print('Finished metals computation.')

    if mpi_rank == 0:
        # Two arrays per pair of absorbers: the matrix, named like 'Lya-Si3_1206', and
        # its histograms, 'Lya-Si3_1206-histogram'.
        np.savez(os.path.join(params.corr_dir, 'metals'), **results)


if __name__ == '__main__':
    main()
