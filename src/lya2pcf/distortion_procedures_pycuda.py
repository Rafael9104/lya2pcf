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
precompute_distances = mod.get_function("precompute_distances")
compute_etas = mod.get_function("compute_etas")
compute_d = mod.get_function("compute_d")
order_active = mod.get_function("order_active")
compute_metals = mod.get_function("compute_metals")

# Histograms that metals_per_pixel returns next to the matrix. Must match
# NUM_METAL_HISTOGRAMS in cuda_kernels.cpp: w of the Lya bins (denominator of the matrix), and w, w*z, w*rp,
# w*rt of the bins of the absorbers.
NUM_METAL_HISTOGRAMS = 5


class DistortionGPU:
    """ The forests of one MPI rank on the GPU, the distortion's scratch buffers, and
    the kernel launches that compute the distortion matrix over them.

    Copies the forests of `plan` to the GPU once, to avoid the overhead of copying
    them at every call, and allocates the scratch buffers.
    Parameters:
    plan        pixel_partition.ForestPlan
                The rank's own pixels plus their neighbour buffer. The data*.npy files are
                read one at a time and copied pixel by pixel, never all held in host memory
                (streaming_upload.py); each forest's per-pixel arrays are dropped once
                uploaded.
    shape_hist  shape of the distortion's (rp, rt) histogram
    angmax      maximum angle between two forests that are neighbours
    reject_fraction  fraction of each forest's neighbours that is left out
    metals      True to compute the metal matrices (metals_per_pixel) instead of the
                distortion matrix (distortion_per_pixel). Every buffer with a
                number_of_neighs axis (etas, activeBs, bin_rp/bin_rt...) and the fields
                used only to project the forests belong to the distortion and are not
                allocated. Instead it has the redshift of the pixels, that of the
                quasars, and the distances to the pixels as seen by the pair of
                absorbers being computed (set_absorbers).

    `data` is the {pixel: [forests]} dict distortion_per_pixel's forests come from,
    with the per-pixel arrays already dropped. `clamped_forests` counts the forests
    whose kept neighbours were capped at params.number_of_neighs, and
    `forests_seen` all forests, over the whole run (reported at the end by
    distortion.py).
    """

    def __init__(self, plan, shape_hist, angmax, reject_fraction, metals=False):
        self.metals = metals
        self.shape_hist = shape_hist
        self.angmax = angmax
        self.reject_fraction = reject_fraction
        self.clamped_forests = 0
        self.forests_seen = 0
        # The neighbours kept for each forest are a random subset.
        random.seed(1)

        self.total_bins = np.prod(shape_hist)
        total_bins = self.total_bins

        count_forests = plan.count_forests
        # The kernels take this as an int argument, which pycuda can only marshal
        # from a fixed-width type, not a plain Python int.
        self.max_lenght = np.int32(plan.max_lenght)
        max_lenght = self.max_lenght

        # Checked before anything is allocated, so a slice that does not fit is
        # reported as a whole rather than as whichever allocation happened to fail.
        # int() guards against the int32 max_lenght overflowing these products.
        itemsize = np.dtype(params.gpu_dtype).itemsize
        ml, neighs, bins = int(max_lenght), params.number_of_neighs, int(total_bins)
        forest_bytes = count_forests * ml * itemsize
        common_bytes = (
            3 * forest_bytes                             # dc, we, dl (redshift for the metals)
            + bins * bins * itemsize)                    # dist_hist
        # Lyman alpha distances are gran_dc_d already; only the other absorbers of a
        # pair need a buffer, and only for the pair being computed.
        number_of_distances = max((len(set(pair) - {'Lya'}) for pair in params.metal_pairs), default=0)
        if metals:
            gpu_support.require_memory(
                common_bytes
                + NUM_METAL_HISTOGRAMS * bins * itemsize # histogram
                + 4 * count_forests * itemsize           # x, y, z, z_qso
                + number_of_distances * forest_bytes,    # dc_metals
                "metal matrix buffers (longest forest %d pixels, %d bins)" % (ml, bins),
                ["coadd/rebin the deltas: every forest buffer scales with the forest length",
                 "split the run over more GPUs, so each one holds fewer forests",
                 "use coarser binning (larger bin_size_r, or smaller rmax)"])
            big_fields = ('dc', 'we', 'redshift')
            small_fields = ('x', 'y', 'z', 'z_qso')
        else:
            gpu_support.require_memory(
                common_bytes
                + bins * itemsize                            # weight_B
                + 5 * count_forests * itemsize               # x, y, z, odl2, omega
                + 4 * bins * ml * neighs * itemsize          # etas12/21/13/31
                + 4 * bins * neighs * itemsize               # etas22/23/32/33
                + bins * neighs + bins * neighs * 4          # activeBs + index
                + neighs * 4                                 # index_j
                + 2 * ml * ml * neighs * 4,                  # bin_rp/bin_rt
                "distortion buffers (longest forest %d pixels, %d neighbours, %d bins)"
                % (ml, neighs, bins),
                ["coadd/rebin the deltas upstream: the bin_rp/bin_rt buffers scale "
                 "as the square of the forest length, so coadding by 3 saves about 9x",
                 "lower 'number_of_neighs' in parameters.yml, which scales most buffers",
                 "use coarser binning (larger bin_size_r, or smaller rmax)"])
            big_fields = ('dc', 'we', 'delta_lambda')
            small_fields = ('x', 'y', 'z', 'omega_delta_lambda2', 'omega')

        big, small, self.data = streaming_upload.stream_forests_to_gpu(
            plan, big_fields, small_fields, params.gpu_dtype)
        self.gran_dc_d, self.gran_we_d = big['dc'], big['we']
        self.gran_x_d, self.gran_y_d, self.gran_z_d = small['x'], small['y'], small['z']
        if metals:
            self.gran_redshift_d, self.gran_z_qso_d = big['redshift'], small['z_qso']
            self.dc_metals_d = [cuda.mem_alloc(forest_bytes) for _ in range(number_of_distances)]
            self.absorbers = None
            # Forests copied at once by set_absorbers, about 64 MB of host memory.
            self.distance_batch = max(1, 64*2**20 // (ml * itemsize))
            self.count_forests = count_forests
            # Pixels of each forest, by index.
            self.sizes = np.zeros(count_forests, dtype = np.int32)
            for forests in self.data.values():
                for forest in forests:
                    self.sizes[forest.index] = forest.num_points
            self.neighbors_cache = {}
        else:
            self.gran_dl_d = big['delta_lambda']
            self.gran_odl2_d, self.gran_omega_d = small['omega_delta_lambda2'], small['omega']

        self.numpix_d = gpuarray.to_gpu(np.array(shape_hist, dtype = np.int32))

        ldist = np.empty((total_bins,total_bins), dtype = params.gpu_dtype).nbytes
        self.dist_hist_d = cuda.mem_alloc(ldist)

        self.binner_d = gpuarray.to_gpu(np.array([params.numpix_rp / params.rmax, params.numpix_rt / params.rmax], dtype = params.gpu_dtype))

        if not metals:
            self._allocate_distortion_buffers()

    def _allocate_distortion_buffers(self):
        """ The scratch buffers only the distortion matrix needs: everything with a
        number_of_neighs axis. """
        shape_hist, total_bins, max_lenght = self.shape_hist, self.total_bins, self.max_lenght

        self.weight_B_d = gpuarray.to_gpu(np.zeros(total_bins, dtype = params.gpu_dtype))

        # compute_d's per-block cache of order_active's output (see the kernel's
        # own comment and IMPROVEMENTS.md #22): one tot_pix-wide int32 slice per
        # distinct neighbour (blockDim.z) the block covers, sized for the worst
        # case since the real per-neighbour count is only known at kernel
        # runtime. Checked once here, at the same size for every launch, for the
        # same reason as pair_correlation's shared-memory check in
        # correlation_procedures_pycuda.py.
        self.compute_d_shared_bytes = (
            params.distortion_threads_per_block[2] * int(total_bins) * np.dtype(np.int32).itemsize)
        max_shared = cuda.Context.get_device().get_attribute(
            cuda.device_attribute.MAX_SHARED_MEMORY_PER_BLOCK)
        if self.compute_d_shared_bytes > max_shared:
            raise RuntimeError(
                "compute_d's per-block active-bin cache needs %d bytes of shared "
                "memory (distortion_threads_per_block[2]=%d * %d bins * %d bytes), "
                "but this GPU only has %d bytes per block. Use fewer/coarser bins "
                "(numpix_rp x numpix_rt, from rmax and bin_size_r in "
                "parameters.yml) or a smaller distortion_threads_per_block[2] to fit."
                % (self.compute_d_shared_bytes, params.distortion_threads_per_block[2],
                   int(total_bins), np.dtype(np.int32).itemsize, max_shared))

        # Sizes in bytes of the etas buffers (the ones with a pixel axis, the ones
        # without) and of index_j; memset to zero for every forest.
        self.etas_long_bytes = np.empty(shape_hist + (max_lenght,params.number_of_neighs), dtype = params.gpu_dtype).nbytes
        self.etas_short_bytes = np.empty(shape_hist + (params.number_of_neighs,), dtype = params.gpu_dtype).nbytes
        self.index_j_bytes = np.empty((params.number_of_neighs,), dtype = np.int32).nbytes

        self.etas12 = cuda.mem_alloc(self.etas_long_bytes)
        self.etas21 = cuda.mem_alloc(self.etas_long_bytes)
        self.etas22 = cuda.mem_alloc(self.etas_short_bytes)
        self.etas13 = cuda.mem_alloc(self.etas_long_bytes)
        self.etas31 = cuda.mem_alloc(self.etas_long_bytes)
        self.etas23 = cuda.mem_alloc(self.etas_short_bytes)
        self.etas32 = cuda.mem_alloc(self.etas_short_bytes)
        self.etas33 = cuda.mem_alloc(self.etas_short_bytes)
        self.activeBs = gpuarray.zeros(shape_hist + (params.number_of_neighs,), dtype = np.bool_)
        self.activeBs_index = gpuarray.zeros(shape_hist + (params.number_of_neighs,), dtype = np.int32)
        self.index_j = cuda.mem_alloc(self.index_j_bytes)

        size_auxiliars_int = np.empty((max_lenght, max_lenght, params.number_of_neighs), dtype = np.int32).nbytes
        self.bin_rt = cuda.mem_alloc(size_auxiliars_int)
        self.bin_rp = cuda.mem_alloc(size_auxiliars_int)

    def distortion_per_pixel(self, forest_list):
        """ This function loops over the forests in a pixel and finds its neighbors
        I will use the method by Helion and only setting r1 as the center node
        of the triangle.
        """
        shape_hist = self.shape_hist
        max_lenght = self.max_lenght

        # Preparing data structure for the partial histograms
        dist_hist = np.empty((self.total_bins, self.total_bins), dtype = params.gpu_dtype)

        cuda.memset_d8_async(self.dist_hist_d, 0, dist_hist.nbytes)
        self.weight_B_d.fill(0)

        for forest1 in forest_list[:]:
            # Preparing the data structure for the auxiliar histograms
            cuda.memset_d8_async(self.etas12, 0, self.etas_long_bytes)
            cuda.memset_d8_async(self.etas13, 0, self.etas_long_bytes)
            cuda.memset_d8_async(self.etas21, 0, self.etas_long_bytes)
            cuda.memset_d8_async(self.etas31, 0, self.etas_long_bytes)
            cuda.memset_d8_async(self.etas22, 0, self.etas_short_bytes)
            cuda.memset_d8_async(self.etas23, 0, self.etas_short_bytes)
            cuda.memset_d8_async(self.etas32, 0, self.etas_short_bytes)
            cuda.memset_d8_async(self.etas33, 0, self.etas_short_bytes)
            cuda.memset_d8_async(self.index_j, 0, self.index_j_bytes)
            forest1_lenght = forest1.num_points
            # Looking for neighbors
            neighbors_full = forest1.neighborhood(self.data, self.angmax)
            number_of_neighs_full = len(neighbors_full)
            self.forests_seen += 1
            number_of_neighs = int(np.ceil(number_of_neighs_full*(1.-self.reject_fraction)))
            # The scratch buffers are sized for params.number_of_neighs neighbours
            # per forest; keeping more would make the kernels index past them.
            if number_of_neighs > params.number_of_neighs:
                number_of_neighs = params.number_of_neighs
                self.clamped_forests += 1
            # Choosing only a percentage of the pairs
            random.shuffle(neighbors_full)
            neighbors = neighbors_full[:number_of_neighs]
            neigh_index = np.array([forest2.index for forest2 in neighbors], dtype = np.int32)
            neigh_sizes = np.array([forest2.num_points for forest2 in neighbors], dtype = np.int32)
            base = np.array([forest1.index, forest1_lenght, number_of_neighs], dtype = np.int32)

            self.activeBs.fill(0)
            self.activeBs_index.fill(-1)

            if number_of_neighs == 0:
                # This forest have zero neighbors
                continue
            base_d = gpuarray.to_gpu(base)
            neigh_index_d = gpuarray.to_gpu(neigh_index)
            neigh_sizes_d = gpuarray.to_gpu(neigh_sizes)

            # Computing the total number of blocks per kernel. It is determined by the number of elements to be computed.
            total_blocks_x = int(np.ceil(forest1_lenght / params.distortion_threads_per_block[0]))
            # y only needs to cover this launch's actual kept neighbours
            # (neigh_sizes), not the dataset-wide max_lenght every forest's
            # buffer slot is padded to -- a forest1's neighbours are usually
            # shorter than the longest forest in the whole set, so this skips
            # blocks that would do no work (every thread in them fails the
            # kernels' own `j < size2` check). Safe by construction: no
            # neighbour's size2 exceeds neigh_sizes.max(), so no valid j is cut
            # off. See IMPROVEMENTS.md #22.
            total_blocks_y = int(np.ceil(int(neigh_sizes.max()) / params.distortion_threads_per_block[1]))
            total_blocks_z = int(np.ceil(number_of_neighs / params.distortion_threads_per_block[2]))
            total_blocks_dist = (total_blocks_x, total_blocks_y, total_blocks_z)
            total_blocks_x2 = int(np.ceil(shape_hist[0]*shape_hist[1] / params.threads_per_block_2d[0]))
            total_blocks_y2 = int(np.ceil(number_of_neighs / params.threads_per_block_2d[1]))
            total_blocks_ordering = (total_blocks_x2, total_blocks_y2, 1)
            # order_active is 2D (it never reads a z thread/block index), but
            # pycuda's block= always takes a 3-tuple, so the unused z=1 is
            # appended here rather than carried in parameters.yml.
            block_ordering = params.threads_per_block_2d + (1,)

            # This kernel precomputes the distances from forest1 to every other forest in its neighborhood
            precompute_distances(max_lenght, base_d, neigh_index_d, neigh_sizes_d, self.binner_d,
                self.gran_x_d, self.gran_y_d, self.gran_z_d, self.gran_dc_d,
                self.bin_rp, self.bin_rt,
                block = params.distortion_threads_per_block, grid = total_blocks_dist)


            compute_etas(max_lenght, self.numpix_d, base_d, neigh_index_d, neigh_sizes_d,
                self.gran_we_d, self.gran_dl_d, self.bin_rp, self.bin_rt,
                self.gran_odl2_d, self.gran_omega_d,
                self.activeBs,
                self.etas12, self.etas21, self.etas22, self.etas13, self.etas31, self.etas23, self.etas32, self.etas33,
                self.weight_B_d,
                block = params.distortion_threads_per_block, grid = total_blocks_dist)


            order_active(self.activeBs, self.activeBs_index, self.numpix_d, base_d, self.index_j,
                block=block_ordering, grid=total_blocks_ordering)


            compute_d(max_lenght, self.numpix_d, base_d, neigh_index_d, neigh_sizes_d,
                self.gran_we_d, self.gran_dl_d,
                self.bin_rp, self.bin_rt,
                self.activeBs_index, self.index_j,
                self.etas12, self.etas21, self.etas22, self.etas13, self.etas31, self.etas23, self.etas32, self.etas33,
                self.dist_hist_d,
                block = params.distortion_threads_per_block, grid = total_blocks_dist,
                shared = self.compute_d_shared_bytes
                )

        cuda.memcpy_dtoh(dist_hist, self.dist_hist_d)
        weight_B = self.weight_B_d.get()

        return (dist_hist, weight_B)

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
        # they are copied to the GPU once. Not capped at params.number_of_neighs: no
        # buffer here has that dimension.
        forests, starts, neigh_index = [], [], []
        total_neighs = 0
        for forest1 in forest_list:
            self.forests_seen += 1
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
