import numpy as np
import random

import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  (creates the CUDA context every pycuda call in this module uses)
import pycuda.gpuarray as gpuarray

from . import parameters as params
from . import cosmology
from . import gpu_support
from . import streaming_upload

mod = gpu_support.compile_kernels()
compute_metals = mod.get_function("compute_metals")

# Histograms that metals_per_pixel returns next to the matrix. Must match
# NUM_METAL_HISTOGRAMS in cuda_kernels.cpp: w of the Lya bins (denominator of the
# matrix), and w, w*z, w*rp, w*rt of the bins of the absorbers.
NUM_METAL_HISTOGRAMS = 5


class MetalsGPU:
    """ The forests of one MPI rank on the GPU, and the kernel launches that compute
    the metal matrices over them.

    Copies the forests of `plan` to the GPU once. The pair of absorbers to compute is
    chosen with set_absorbers, and metals_per_pixel computes its matrix.
    Parameters:
    plan        pixel_partition.ForestPlan
                The rank's own pixels plus their neighbour buffer. The data*.npy files are
                read one at a time and copied pixel by pixel (streaming_upload.py).
    shape_hist  shape of the (rp, rt) histogram
    angmax      maximum angle between two forests that are neighbours
    reject_fraction  fraction of each forest's neighbours that is left out

    `data` is the {pixel: [forests]} dict metals_per_pixel's forests come from.
    """

    def __init__(self, plan, shape_hist, angmax, reject_fraction):
        self.shape_hist = shape_hist
        self.angmax = angmax
        self.reject_fraction = reject_fraction
        # The neighbours kept for each forest are a random subset.
        random.seed(1)

        self.total_bins = np.prod(shape_hist)
        self.count_forests = plan.count_forests
        # The kernel takes this as an int argument, which pycuda can only marshal
        # from a fixed-width type, not a plain Python int.
        self.max_lenght = np.int32(plan.max_lenght)

        # Lyman alpha distances are gran_dc_d already; only the other absorbers of a
        # pair need a buffer, and only for the pair being computed.
        number_of_distances = max((len(set(pair) - {'Lya'}) for pair in params.metal_pairs), default=0)

        # Checked before anything is allocated, so a slice that does not fit is
        # reported as a whole rather than as whichever allocation happened to fail.
        # int() guards against the int32 max_lenght overflowing these products.
        itemsize = np.dtype(params.gpu_dtype).itemsize
        ml, bins = int(self.max_lenght), int(self.total_bins)
        forest_bytes = self.count_forests * ml * itemsize
        gpu_support.require_memory(
            (3 + number_of_distances) * forest_bytes     # dc, we, redshift, dc_metals
            + 4 * self.count_forests * itemsize          # x, y, z, z_qso
            + NUM_METAL_HISTOGRAMS * bins * itemsize     # histogram
            + bins * bins * itemsize,                    # dist_hist
            "metal matrix buffers (longest forest %d pixels, %d bins)" % (ml, bins),
            ["coadd/rebin the deltas: every forest buffer scales with the forest length",
             "split the run over more GPUs, so each one holds fewer forests",
             "use coarser binning (larger bin_size_r, or smaller rmax)"])

        big, small, self.data = streaming_upload.stream_forests_to_gpu(
            plan, ('dc', 'we', 'redshift'), ('x', 'y', 'z', 'z_qso'), params.gpu_dtype)
        self.gran_dc_d, self.gran_we_d, self.gran_redshift_d = big['dc'], big['we'], big['redshift']
        self.gran_x_d, self.gran_y_d, self.gran_z_d = small['x'], small['y'], small['z']
        self.gran_z_qso_d = small['z_qso']

        self.dc_metals_d = [cuda.mem_alloc(forest_bytes) for _ in range(number_of_distances)]
        self.absorbers = None
        # Forests copied at once by set_absorbers, about 64 MB of host memory.
        self.distance_batch = max(1, 64*2**20 // (ml * itemsize))

        # Pixels of each forest, by index.
        self.sizes = np.zeros(self.count_forests, dtype = np.int32)
        for forests in self.data.values():
            for forest in forests:
                self.sizes[forest.index] = forest.num_points
        self.neighbors_cache = {}

        self.dist_hist_d = cuda.mem_alloc(bins * bins * itemsize)

    def set_absorbers(self, absorber1, absorber2):
        """ Prepares the distances of a pair of absorbers (names in params.absorbers):
        afterwards dc_abs1_d and dc_abs2_d hold the distance to each pixel if its
        absorption came from absorber1 and absorber2, with the layout of gran_dc_d.

        They are computed from the redshifts on the GPU, in batches, since the forests
        are not kept in host memory. Padding pixels are left at zero.
        """
        free = list(self.dc_metals_d)
        distances = {'Lya': self.gran_dc_d}
        slot_bytes = int(self.max_lenght) * np.dtype(params.gpu_dtype).itemsize
        for name in (absorber1, absorber2):
            if name in distances:
                continue
            distances[name] = free.pop()
            for first in range(0, self.count_forests, self.distance_batch):
                count = min(self.distance_batch, self.count_forests - first)
                redshift = np.empty((count, int(self.max_lenght)), dtype = params.gpu_dtype)
                cuda.memcpy_dtoh(redshift, int(self.gran_redshift_d) + first * slot_bytes)
                real = redshift > 0
                z_absorber = (1. + redshift[real].astype(np.float64))*params.lambdaa/params.absorbers[name] - 1.
                dc = np.zeros_like(redshift)
                dc[real] = cosmology.dc_interpol(z_absorber)
                cuda.memcpy_htod(int(distances[name]) + first * slot_bytes, dc)
        self.dc_abs1_d, self.dc_abs2_d = distances[absorber1], distances[absorber2]
        self.absorbers = (absorber1, absorber2)

    def metals_per_pixel(self, forest_list):
        """ Metal matrix of the current pair of absorbers (set_absorbers) over the
        forests of a healpix pixel.

        The neighbours kept are drawn independently for every pair of absorbers:
        the random generator is not reset between pairs.

        Returns (dist_hist, histogram). dist_hist is the matrix before dividing by the
        weights, [Lya bin, absorbers bin]. histogram has shape (5,) + shape_hist:
            0: w     in the bin given by the Lya distances, of every pair in range
            1: w     in the bin given by the distances of the absorbers, as the next ones
            2: w*z   (z = mean redshift of the pair of absorbers)
            3: w*rp
            4: w*rt
        dist_hist is to be divided by histogram 0; histograms 2, 3 and 4 by histogram 1.
        """
        max_lenght = self.max_lenght

        # Preparing data structure for the partial histograms
        dist_hist = np.empty((self.total_bins, self.total_bins), dtype = params.gpu_dtype)
        cuda.memset_d8_async(self.dist_hist_d, 0, dist_hist.nbytes)

        # The five of them, one after the other, in a single buffer.
        histogram = np.zeros((NUM_METAL_HISTOGRAMS,) + tuple(self.shape_hist), dtype = params.gpu_dtype)
        histogram_d = cuda.mem_alloc(histogram.nbytes)
        cuda.memcpy_htod(histogram_d, histogram)

        # Properties of the two absorbers: lambda_Lya/lambda, so that
        # 1+z_absorber = (1+z)*ratio, and the exponent of their redshift evolution.
        # numpy scalars, which the kernel takes by value.
        myfloat = params.gpu_dtype
        ratio1, ratio2 = (myfloat(params.lambdaa/params.absorbers[name]) for name in self.absorbers)
        exponent1, exponent2 = (myfloat(params.gammaovertwo if name == 'Lya' else params.gamma_metals/2)
            for name in self.absorbers)
        # Different absorbers: every pair of pixels also contributes with them swapped.
        add_reverse = np.int32(self.absorbers[0] != self.absorbers[1])

        # The neighbours of all the forests of the pixel, one after the other, so that
        # they are copied to the GPU once.
        forests, starts, neigh_index = [], [], []
        total_neighs = 0
        for forest1 in forest_list:
            neighbors_full = self._neighbors_index(forest1)
            number_of_neighs = int(np.ceil(len(neighbors_full)*(1.-self.reject_fraction)))
            if number_of_neighs == 0:
                # This forest have zero neighbors
                continue
            # Choosing only a percentage of the pairs
            if number_of_neighs < len(neighbors_full):
                neighbors_full = neighbors_full[random.sample(range(len(neighbors_full)), number_of_neighs)]
            forests.append((forest1, number_of_neighs))
            starts.append(total_neighs)
            neigh_index.append(neighbors_full)
            total_neighs += number_of_neighs

        if total_neighs > 0:
            neigh_index = np.concatenate(neigh_index)
            neigh_index_d = gpuarray.to_gpu(neigh_index)
            neigh_sizes_d = gpuarray.to_gpu(self.sizes[neigh_index])

            numpix_rp, numpix_rt = np.int32(self.shape_hist[0]), np.int32(self.shape_hist[1])
            threads_per_block = (1,) + params.metals_threads_per_block
            bytes_int = np.dtype(np.int32).itemsize

            for (forest1, number_of_neighs), start in zip(forests, starts):
                # gran_dc_d, dc_abs1_d and dc_abs2_d can be the same buffer (set_absorbers).
                compute_metals(np.int32(forest1.index), np.int32(forest1.num_points), np.int32(number_of_neighs),
                    np.uintp(neigh_index_d.ptr + start*bytes_int), np.uintp(neigh_sizes_d.ptr + start*bytes_int),
                    numpix_rp, numpix_rt, max_lenght,
                    myfloat(params.rpmax), myfloat(params.rtmax),
                    self.gran_x_d, self.gran_y_d, self.gran_z_d, self.gran_we_d,
                    self.gran_dc_d, self.dc_abs1_d, self.dc_abs2_d,
                    self.gran_redshift_d, self.gran_z_qso_d,
                    ratio1, ratio2, exponent1, exponent2, myfloat(params.z_ref), add_reverse,
                    self.dist_hist_d, histogram_d,
                    block = threads_per_block, grid = (forest1.num_points, 1, 1))

        # These copies wait for all the launches.
        cuda.memcpy_dtoh(dist_hist, self.dist_hist_d)
        cuda.memcpy_dtoh(histogram, histogram_d)

        return (dist_hist, histogram)

    def _neighbors_index(self, forest1):
        """ Indices of the neighbours of a forest. They are searched for once and kept for
        the next pairs of absorbers; which of them are used is drawn for every pair. """
        if forest1.index not in self.neighbors_cache:
            self.neighbors_cache[forest1.index] = np.array(
                [forest2.index for forest2 in forest1.neighborhood(self.data, self.angmax)], dtype = np.int32)
        return self.neighbors_cache[forest1.index]
