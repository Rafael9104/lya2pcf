"""
    This program takes the histogram files computed by the correlation step
    and outputs the correlation, covariance matrix and plots.
"""
import glob
import os
import argparse
import numpy as np
from numba.core.decorators import jit
import fitsio
import warnings

from . import parameters as params

@jit(nopython=True, nogil=True)
def bin_coordinates(numpix_r_p, numpix_r_t):
    r_p_l = list()
    r_t_l = list()

    for label in range(1, numpix_r_p + 1, 1):
        for label2 in range(1, numpix_r_t + 1, 1):
            r_p_auxiliar = label
            r_t_auxiliar = label2
            r_t_l.append(r_t_auxiliar)
            r_p_l.append(r_p_auxiliar)
        
    r_p = np.array(r_p_l)
    r_t = np.array(r_t_l)

    return r_p, r_t

@jit(nopython=True, nogil=True)
def cov(xi, weight):
    num_elements = len(xi[0])
    xi_weight = xi*weight

    means_l = list()
    for i in range(len(xi[0])):
        mean_auxiliar = np.sum(xi_weight[:,i]) /  np.sum(weight[:,i])
        means_l.append(mean_auxiliar)
    means = np.array(means_l)

    covariance_matrix = np.zeros((num_elements, num_elements))
    for label in range(len(xi[0])):
        bins_product = (weight[:,label]*(xi[:,label] - means[label]))*(weight[:,label]*(xi[:,label] - means[label]))
        covariance_matrix[label, label] = np.sum(bins_product)/(np.sum(weight[:,label])*np.sum(weight[:,label]))
        for label2 in range(label + 1, len(xi[0])):
            bins_product2 = (weight[:,label]*(xi[:,label] - means[label]))*(weight[:,label2]*(xi[:,label2] - means[label2]))
            covariance_matrix[label, label2] = np.sum(bins_product2)/(np.sum(weight[:,label])*np.sum(weight[:,label2]))
            covariance_matrix[label2, label] = covariance_matrix[label, label2]
            
    print("Computed covariance matrix...")
    
    return covariance_matrix, means

def cov_smooth(xi, weight, r_p, r_t, covariance_matrix):
        
    variance = np.diagonal(covariance_matrix)
    if np.any(variance == 0.):
        print('WARNING: Data has some empty bins. Returning the unsmoothed covariance')
        return covariance_matrix

    normalization_factor = np.sqrt(np.outer(variance, variance)) 
    correlation_matrix = covariance_matrix / normalization_factor
    
    num_elements = variance.shape[0]
    num_bins = np.sqrt(len(xi[0]))
    
    correlation_smooth = np.zeros((num_elements, num_elements))
    correlation_sum = np.zeros((int(num_bins), int(num_bins)))
    correlation_counts = np.zeros((int(num_bins), int(num_bins)))

    #add together the elements of correlation matrix with similar separations from parallel and
    #perpendicular distances. We consider those separations like parallel and perpendicular steps.

    for label in range(num_elements):
        for label2 in range(label + 1, num_elements):
            step_r_p = round(abs(r_p[label2] - r_p[label]))
            step_r_t = round(abs(r_t[label2] - r_t[label]))
            correlation_sum[step_r_p, step_r_t] += correlation_matrix[label, label2]
            correlation_counts[step_r_p, step_r_t] += 1

    for label in range(num_elements):
        correlation_smooth[label, label] = correlation_matrix[label, label]
        for label2 in range(label + 1, num_elements):
            step_r_p = round(abs(r_p[label2] - r_p[label]))
            step_r_t = round(abs(r_t[label2] - r_t[label]))
            correlation_smooth[label, label2] = (correlation_sum[step_r_p, step_r_t] / correlation_counts[step_r_p, step_r_t])
            correlation_smooth[label2, label] = correlation_smooth[label, label2]

    covariance_smooth = correlation_smooth * normalization_factor
    
    return  covariance_smooth

# For large matrices
def diag_error(da,we):

    mda = (da*we).sum(axis=0)
    swe = we.sum(axis=0)
    w = swe>0.
    mda[w] /= swe[w]

    wda = we*(da-mda)

    print("Computing errors...")

    error2 = (wda**2).sum(axis=0)
    error = np.sqrt(error2)
    error[w] /= swe[w]

    return error, mda


def export_metals():
    """ Writes the metal matrices of metals.npz to metals.out.gz, in the layout that Vega
    reads (with new_metals = False): the binning in the header of the HDU 1, and in the
    HDU 2, for every pair of absorbers, the columns RP_, RT_, Z_ and DM_ followed by the
    names of the two. WDM_ is the weight each row of DM_ was divided by; Vega ignores it.
    """
    metals = np.load(os.path.join(params.corr_dir, 'metals.npz'))
    shape_hist = (params.numpix_rp, params.numpix_rt)
    n_rows = params.numpix_rp * params.numpix_rt
    rp_center, rt_center = (np.array(axis, dtype = float).ravel() for axis in np.meshgrid(
        (np.arange(params.numpix_rp) + 0.5) * params.rpmax / params.numpix_rp,
        (np.arange(params.numpix_rt) + 0.5) * params.rtmax / params.numpix_rt, indexing = 'ij'))

    pairs = [name for name in metals.files if not name.endswith('-histogram')]
    info, columns = [], {}
    for pair in pairs:
        if pair + '-histogram' not in metals.files or metals[pair + '-histogram'].shape != (5,) + shape_hist:
            raise ValueError('metals.npz does not have the histograms of ' + pair + ' with the bins of the '
                'parameters file. Run lya2pcf-metals again.')
        weight_A, weight_B, z_hist, rp_hist, rt_hist = metals[pair + '-histogram'].reshape(5, n_rows)
        # The averages of the coordinates are over the pairs of absorbers that fell in each bin,
        # i.e. in the columns of the matrix. A bin without any gets its center and the average z.
        filled = weight_B != 0
        rp, rt = rp_center.copy(), rt_center.copy()
        z = np.full(n_rows, z_hist.sum() / weight_B.sum() if filled.any() else params.z_ref)
        rp[filled] = rp_hist[filled] / weight_B[filled]
        rt[filled] = rt_hist[filled] / weight_B[filled]
        z[filled] = z_hist[filled] / weight_B[filled]
        if not filled.any():
            warnings.warn('The matrix of ' + pair + ' is zero: the two absorbers are never within rmax of each other.')

        absorbers = pair.split('-')
        if not set(absorbers) <= set(params.absorbers):
            raise ValueError('metals.npz has the pair ' + pair + ', with a metal that is not in the parameters file.')
        name = '_'.join(params.vega_names.get(absorber, absorber) for absorber in absorbers)
        columns['RP_' + name] = rp
        columns['RT_' + name] = rt
        columns['Z_' + name] = z
        columns['DM_' + name] = metals[pair]
        columns['WDM_' + name] = weight_A
        info.append((name, *(params.absorbers[absorber] for absorber in absorbers)))

    for absorber in sorted(set('-'.join(pairs).split('-')) - set(params.vega_names)):
        warnings.warn('The metal ' + absorber + ' is not in vega_names, in the parameters file: it is '
            'exported with that name, which Vega may not know.')

    header = {
    'RPMIN': 0,
    'RPMAX': params.rpmax,
    'RTMAX': params.rtmax,
    'NP': params.numpix_rp,
    'NT': params.numpix_rt,
    'ZREF': params.z_ref,
    'GAMMA': params.gamma,
    'GAMMAMET': params.gamma_metals,
    'OMEGAM': params.Omm,
    'OMEGAR': 0,
    'OMEGAK': 0,
    'WL': -1}
    info = np.array(info, dtype = [('PAIR', 'S' + str(max(len(row[0]) for row in info))), ('LAMBDA1', 'f8'), ('LAMBDA2', 'f8')])
    with fitsio.FITS(os.path.join(params.corr_dir, 'metals.out.gz'), 'rw', clobber = True) as fits_file:
        fits_file.write(info, extname = 'INFO', header = header)
        fits_file.write(list(columns.values()), names = list(columns), extname = 'METALS')
    print('The metal matrices were exported to metals.out.gz.')


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description='This program takes the histogram files computed by the correlation step and outputs the correlation.')
    parser.add_argument('--write-coordinates', action = 'store_true', required = False,
        help = 'Write arrays (rp, rt, z) with the weighted average coordinates of each point of the correlation function.')
    parser.add_argument('--diagonal-error', action = 'store_true', required = False,
        help = 'For large number of bins, specially in the three-point correlation, the errors are estimated without the full covariance.')
    args = parser.parse_args()

    shape_hist = (params.numpix_rp, params.numpix_rt)
    name_partials = '2d_histogram_pixel_*'
    # Name of the outputs
    cor_name_file = 'correlation_2d'
    error_name_file = 'error_2d'
    fits_name_file = "correlation.out.gz"


    # First, since it does not depend on the correlation.
    if os.path.exists(os.path.join(params.corr_dir, 'metals.npz')):
        export_metals()

    print('Looking for histogram files in ' + params.corr_dir)
    histogram_files = glob.glob(os.path.join(params.corr_dir, name_partials))
    total_files = len(histogram_files)
    print('In total ' + str(total_files) + ' files were found.')


    we_list = []
    cor_list = []
    counter = 0
    # Sums over all pixels of the histograms of w, w*rp, w*rt and w*z, whose ratios
    # are the weighted averages of rp, rt and z in each bin.
    w_total = np.zeros(shape_hist)
    rp_total = np.zeros(shape_hist)
    rt_total = np.zeros(shape_hist)
    z_total = np.zeros(shape_hist)
    for file in histogram_files:
        histograms = np.load(file)
        if len(histograms) != 5:
            raise ValueError(file + ' has ' + str(len(histograms)) + ' histograms, but 5 are needed '
                '(w, delta*w, w*z, w*rp, w*rt). It comes from an older version of the correlation step: run it again.')
        w_hist, dw_hist, z_hist, rp_hist, rt_hist = histograms
        if counter == 0:
            shape = w_hist.shape
        w_total += w_hist
        rp_total += rp_hist
        rt_total += rt_hist
        z_total += z_hist

        w_hist = w_hist.flatten()
        dw_hist = dw_hist.flatten()
        we_list.append(w_hist)
        # Computing the partial correlation for one pixel
        cor_list.append(np.divide(dw_hist, w_hist, out = np.zeros_like(dw_hist), where = w_hist != 0))
        counter += 1
        print('Reading progress ' + str(int(counter/total_files*100)) + '%')
    da = np.array(cor_list)
    we = np.array(we_list)
    if args.diagonal_error:
        print('We are computing diagonal error, not the full covariance.')
        error, correlation = diag_error(da, we)
    else:
        covariance_not_smooth, correlation = cov(da, we)
        bin_r_p, bin_r_t = bin_coordinates(params.numpix_rp, params.numpix_rt)
        covariance = cov_smooth(da, we, bin_r_p, bin_r_t, covariance_not_smooth)
        error = np.sqrt(np.diagonal(covariance))
        np.save(os.path.join(params.corr_dir, 'covariance'), covariance)
        print('The smoothed covariance was saved.')
        np.save(os.path.join(params.corr_dir, 'covariance_not_smooth'), covariance_not_smooth)
        print('The unsmoothed covariance was saved.')

    # We reshape the correlation and error arrays to their original shape.
    correlation = np.reshape(correlation, shape)
    error = np.reshape(error, shape)
    np.save(os.path.join(params.corr_dir, cor_name_file), correlation)
    np.save(os.path.join(params.corr_dir, error_name_file), error)
    print('The correlation and error were saved.')

    # The coordinates of each bin are the averages of rp, rt and z over all the pairs
    # that fell in it, weighted like the correlation itself (sum of w*x / sum of w).
    # A bin without any pair has no average: it gets the center of the bin for rp and rt,
    # and the average z of the whole histogram for z.
    rp = np.zeros(shape_hist)
    rt = np.zeros(shape_hist)
    for i in range(params.numpix_rp):
            for j in range(params.numpix_rt):
                rp[i,j]=(i + 0.5)*params.rpmax / params.numpix_rp
                rt[i,j]=(j + 0.5)*params.rtmax / params.numpix_rt
    z = np.full(shape_hist, z_total.sum() / w_total.sum())
    filled = w_total != 0
    rp[filled] = rp_total[filled] / w_total[filled]
    rt[filled] = rt_total[filled] / w_total[filled]
    z[filled] = z_total[filled] / w_total[filled]
    if args.write_coordinates:
        print('Writing the coordinates. They are not necessary, but might be useful if you are doing your own analysis.')
        np.save(os.path.join(params.corr_dir, 'rp'), rp)
        np.save(os.path.join(params.corr_dir, 'rt'), rt)
        np.save(os.path.join(params.corr_dir, 'z'), z)

    try:
        distortion = np.load(os.path.join(params.corr_dir, "distortion.npy"))
    except:
        warnings.warn('No distortion.npy found. Compute it first if you want to obtain a fits.gz file with all the outputs.')
        quit()

    fits_file = fitsio.FITS(os.path.join(params.corr_dir, fits_name_file), 'rw', clobber = True)
    
    n_rows = params.numpix_rp * params.numpix_rt
    matrix_type =  ('f8', (n_rows,))
    dtype=[('DA', 'f8'), ('RP', 'f8'), ('RT', 'f8'), ('Z', 'f8'), ('CO',matrix_type), ('DM',matrix_type)]   
    table_data = np.zeros(n_rows, dtype=dtype)
    table_data['DA'] = correlation.flatten()
    # RP, RT and Z are the weighted averages of each bin computed above.
    table_data['RP'] = rp.flatten()
    table_data['RT'] = rt.flatten()
    table_data['Z']  = z.flatten()
    if args.diagonal_error:
        # Only the diagonal is known.
        covariance = np.diag(error.flatten()**2)
    table_data['CO'] = covariance
    table_data['DM'] = distortion
    
    # Effective redshift of the correlation: the Z of each bin (the weighted average from the
    # histogram) averaged with the inverse variance of the bin, over 0 < r < 300 Mpc/h, which is
    # how Vega computes zeff from an exported correlation.
    r = np.sqrt(table_data['RP']**2 + table_data['RT']**2)
    variance = np.diagonal(covariance)
    cells = (r > 0.) & (r < 300.) & (variance > 0.)
    zeff = np.average(table_data['Z'][cells], weights = 1./variance[cells])
    print('Effective redshift of the correlation: ' + str(zeff))

    header = {
    'ZEFF': zeff,
    'RPMIN': 0,
    'RPMAX': params.rpmax,
    'RTMAX': params.rtmax,
    'NP': params.numpix_rp,
    'NT': params.numpix_rt,
    'OMEGAM': params.Omm,
    'OMEGAR': 0,
    'OMEGAK': 0,
    'WL': -1}

    fits_file.write(table_data, extname='COR', header = header)
    fits_file.close()


if __name__ == '__main__':
    main()
 
