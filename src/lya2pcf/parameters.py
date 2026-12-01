"""
    Loads runtime configuration for lya2pcf from a YAML file and computes
    the values that are derived from it.

    The config file loaded is ./parameters.yml by default; override with
    the LYA2PCF_CONFIG environment variable.
"""
import itertools
import os
import warnings
import numpy as np
import yaml

_CONFIG_ENV_VAR = 'LYA2PCF_CONFIG'
_config_path = os.environ.get(_CONFIG_ENV_VAR, 'parameters.yml')

try:
    with open(_config_path) as _f:
        _cfg = yaml.safe_load(_f)
except FileNotFoundError:
    _from = ('the %s environment variable' % _CONFIG_ENV_VAR
              if _CONFIG_ENV_VAR in os.environ else
              'the default filename (%s is not set)' % _CONFIG_ENV_VAR)
    raise FileNotFoundError(
        "lya2pcf could not find its config file.\n"
        "\n"
        "  looked for : %r\n"
        "  resolved to: %s\n"
        "  from       : %s\n"
        "  cwd        : %s\n"
        "\n"
        "parameters.yml is read from the current directory by default, "
        "not from wherever lya2pcf itself is installed -- so this usually "
        "means the command was run from the wrong directory. Either run it "
        "from the directory holding your parameters.yml, or point %s at "
        "one explicitly:\n"
        "\n"
        "  %s=/path/to/parameters.yml <command>\n"
        % (_config_path, os.path.abspath(_config_path), _from, os.getcwd(),
           _CONFIG_ENV_VAR, _CONFIG_ENV_VAR)
    ) from None

# IO parammeters
data_dir = _cfg['data_dir']
corr_dir = _cfg['corr_dir']

# Names of the HDUs and metadata columns in the delta files; see parameters.yml.
# Split by where they are looked up, since the two need different error reports.
delta_hdu_keys = ('delta', 'lambda', 'weight', 'metadata')
delta_column_keys = ('los_id', 'targetid', 'ra', 'dec', 'z_qso')
# z_qso has a default because config files from before the metals do not have it.
delta_keys = {'z_qso': 'Z', **_cfg['delta_keys']}
_missing_keys = [k for k in delta_hdu_keys + delta_column_keys if k not in delta_keys]
if _missing_keys:
    raise ValueError("delta_keys in %s is missing: %s"
                     % (_config_path, ', '.join(_missing_keys)))

# Rebinning (coadding) of the deltas at extraction; see parameters.yml.
rebin = _cfg.get('rebin', 1)
if not isinstance(rebin, int) or isinstance(rebin, bool) or rebin < 1:
    raise ValueError("rebin in %s must be a positive integer, got %r"
                     % (_config_path, rebin))

# Size and number of pixels of correlation outputs
bin_size_r = _cfg['bin_size_r']
rmax = _cfg['rmax']

# For the two point
rpmax = rmax  # Mpc/h
rtmax = rmax  # Mpc/h
numpix_rp = rpmax // bin_size_r
numpix_rt = rtmax // bin_size_r

# For the three point
numpix_mu = _cfg['numpix_mu']
numpix_theta = _cfg['numpix_theta']
numpix_r = rmax // bin_size_r

# Constants
lambdaa = _cfg['lambdaa']  # Anstrongs
la = np.log10(lambdaa)
c = _cfg['c']  # km/s
halfpi = np.pi / 2

# Forest parammeters
gamma = _cfg['gamma']
gammaovertwo = gamma / 2
z_ref = _cfg['z_ref']
nside = _cfg['nside']  # Healpix parammeter
chiquito = _cfg['chiquito_arcsec'] / 3600. * 3.14159 / 180.

# Parameters for the cosmology module
Omm = _cfg['Omm']
OmDE = 1. - Omm
d_H0 = c / 100  # Mpc/h
# Interpolation parammeters for d_c
zmin = _cfg['zmin']
zmax = _cfg['zmax']
nz = _cfg['nz']

# Precision of the two-point correlation kernel: the numpy dtype for the device
# buffers and the matching C type, compiled into the kernel via -DMYFLOAT.
_gpu_precisions = {'float32': (np.float32, 'float'), 'float64': (np.float64, 'double')}
gpu_precision = _cfg['gpu_precision']
if gpu_precision not in _gpu_precisions:
    raise ValueError("gpu_precision must be one of %s, got %r"
                     % (sorted(_gpu_precisions), gpu_precision))
gpu_dtype, gpu_ctype = _gpu_precisions[gpu_precision]

distortion_threads_per_block = tuple(_cfg['distortion_threads_per_block'])
# "2d_threads_per_block" in the YAML, since that's what it is; renamed
# here because Python identifiers can't start with a digit.
threads_per_block_2d = tuple(_cfg['2d_threads_per_block'])
# Threads of compute_metals' blocks: (pixels of a neighbour, neighbours).
metals_threads_per_block = tuple(_cfg.get('metals_threads_per_block', (32, 8)))
max_threads = _cfg['max_threads']

number_of_neighs = _cfg['number_of_neighs']

# Fraction of each forest's neighbours left out of the distortion and metal matrices.
reject_fraction = _cfg.get('reject_fraction', 0.95)

# Metal matrices: the absorbers as {name: rest-frame wavelength in Angstrom}, and
# the pairs of them to compute. The keys are optional, so that config files from
# before the metals still load.
metals = _cfg.get('metals') or {}
if not isinstance(metals, dict):
    raise ValueError("metals in %s must be lines of the form 'name: wavelength', got %r"
                     % (_config_path, metals))
for _name, _wavelength in metals.items():
    if (isinstance(_wavelength, bool) or not isinstance(_wavelength, (int, float))
            or not 0 < _wavelength < float('inf')):
        raise ValueError("the wavelength of metal %s in %s must be a positive number, got %r"
                         % (_name, _config_path, _wavelength))
    # '-' joins the two names of a pair in the output.
    if not isinstance(_name, str) or '-' in _name or _name == 'Lya':
        raise ValueError("%r cannot be the name of a metal in %s: it must be text without '-', "
                         "and Lya is reserved for Lyman alpha" % (_name, _config_path))
absorbers = {'Lya': lambdaa, **metals}
gamma_metals = _cfg.get('gamma_metals', 0)
# Names of the absorbers in the file exported for Vega. vega_names in the config file
# adds to these or replaces them; the metals without one keep their own name.
vega_names = {'Lya': 'LYA', 'Si3_1206': 'SiIII(1207)', 'Si2_1193': 'SiII(1193)', 'Si2_1190': 'SiII(1190)',
              'Si2_1260': 'SiII(1260)', 'C4_1549': 'CIV(eff)', **(_cfg.get('vega_names') or {})}

_all_pairs = [pair for pair in itertools.combinations_with_replacement(absorbers, 2)
              if pair != ('Lya', 'Lya')]
metal_pairs = _cfg.get('metal_pairs') or []
if metal_pairs == 'all':
    metal_pairs = _all_pairs
elif not isinstance(metal_pairs, list):
    raise ValueError("metal_pairs in %s must be a list of pairs or 'all', got %r"
                     % (_config_path, metal_pairs))
else:
    # Stored in the order of the absorbers, so that [A, B] and [B, A] are the same pair.
    _order = {name: k for k, name in enumerate(absorbers)}
    for _pair in metal_pairs:
        if (not isinstance(_pair, list) or len(_pair) != 2
                or any(not isinstance(_name, str) or _name not in absorbers for _name in _pair)
                or _pair == ['Lya', 'Lya']):
            raise ValueError("%r in metal_pairs of %s must be a pair of %s, other than Lya with Lya"
                             % (_pair, _config_path, ', '.join(absorbers)))
    metal_pairs = [tuple(sorted(_pair, key=_order.get)) for _pair in metal_pairs]
    if len(set(metal_pairs)) != len(metal_pairs):
        raise ValueError("metal_pairs in %s has a repeated pair" % _config_path)

# How many of pair_correlation's histograms are accumulated in shared memory.
# None (the default) uses as many as the GPU allows.
shared_histograms = _cfg.get('shared_histograms')

# If using a machine with several cuda devices
# How many GPUs a node has is asked of the machine (mpi_devices.py), not configured.
if 'number_of_cuda_devices' in _cfg:
    warnings.warn("number_of_cuda_devices in %s is no longer used: the GPUs per node are detected. "
                  "Run mpirun with -np <nodes> x <GPUs per node>. Remove the key." % _config_path)
cuda_device_first_number = _cfg['cuda_device_first_number']
