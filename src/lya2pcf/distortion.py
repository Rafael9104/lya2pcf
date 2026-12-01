"""
    Computes the distortion matrix using the deltas. Works the same way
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


def main():

    comm = MPI.COMM_WORLD
    mpi_rank = comm.Get_rank()
    mpi_size = comm.Get_size()

    # Writing log files, one per mpi process
    os.makedirs(params.corr_dir, exist_ok=True)
    log_filename = os.path.join(params.corr_dir, 'thread_' + str(mpi_rank) + '_of_' + str(mpi_size) + '_distortion.log')
    log_file = open(log_filename,"w+")

    if mpi_rank == 0:
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                description='Takes the data*.npy files and computes the distortion matrix of the two point correlation funcion.')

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
    from . import distortion_procedures_pycuda as distortion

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
    disto = np.zeros((total_bins,total_bins))
    weight_A = np.zeros(total_bins)

    print('Maximum angle between pairs of skewers that are used (rad):', angmax)
    print('Rank', mpi_rank, 'owns', len(owned_pixels), 'pixels.')
    log_file.write('\nThis rank owns ' + str(len(owned_pixels)) + ' pixels.')

    gpu = None
    if len(owned_pixels) > 0:
        buffer_pixels = pixel_partition.find_buffer_pixels(owned_pixels, angmax, set(index['pixel_file']))
        log_file.write('\nFound a buffer of ' + str(len(buffer_pixels)) + ' neighbouring pixels from other files.')

        # Streamed to the GPU one data file at a time; see streaming_upload.py.
        plan = pixel_partition.plan_rank_data(params.data_dir, index, owned_pixels, buffer_pixels)
        log_file.write('\nStreaming ' + str(plan.count_forests) + ' forests from ' + str(len(plan.files)) + ' data files to the GPU.')
        gpu = distortion.DistortionGPU(plan, shape_hist, angmax, args.excluded)

        ###############################################################################
        # This is the core of the program, where the distortion matrix is computed    #
        ###############################################################################
        num_pixels_partial = len(owned_pixels)
        log_file.write('\nThis process computes ' + str(num_pixels_partial) + ' pixels, which go from ' +
            str(owned_pixels[0]) + ' to ' + str(owned_pixels[-1]))
        log_file.flush()

        pixel_counter = 0
        for pixel in owned_pixels:

            log_file.write('\nComputing pixel ' + str(pixel) + ', completed ' + str(int(pixel_counter/num_pixels_partial*100)) + '%')
            log_file.flush()

            disto_pix, weight_pix = gpu.distortion_per_pixel(gpu.data[pixel])
            disto += disto_pix
            weight_A += weight_pix

            pixel_counter += 1
            if args.verbose and pixel_counter > 1:
                print('Exiting early due to --verbose option.')
                break
    else:
        log_file.write('\nNo pixels assigned to this rank; nothing to do.')
        print('Rank', mpi_rank, 'has no pixels to compute.')

    if gpu is not None and gpu.clamped_forests > 0:
        clamp_message = ('%d of %d forests (%.2f%%) had more neighbours than number_of_neighs=%d after the '
            'exclusion and were capped.' % (gpu.clamped_forests, gpu.forests_seen,
            100.*gpu.clamped_forests/gpu.forests_seen, params.number_of_neighs))
        print('Rank', mpi_rank, clamp_message)
        log_file.write('\n' + clamp_message)
        log_file.flush()
    print('Finished distortion computation.')
    if mpi_size > 1:
        distortion_total = comm.reduce(disto)
        weight_total = comm.reduce(weight_A)
    else:
        distortion_total  = disto
        weight_total = weight_A

    if mpi_rank == 0:
        # The bins without pairs have zero weight; their rows are left at zero.
        weight_total = weight_total[:, None]
        distortion_total = np.divide(distortion_total, weight_total,
            out = np.zeros_like(distortion_total), where = weight_total != 0)
        np.save(os.path.join(params.corr_dir, 'distortion'), distortion_total)


if __name__ == '__main__':
    main()
