import numpy as np

from mypkgs.processor.numericalmethod import central_diff, central_diff_4thorder
from mypkgs.processor.array_process import broadcast_to_high
from atmospkg.constant import constants

def divergence(u, v, x_1D, y_1D, xaxis = -1, yaxis = -2, ndiff = 2):
    if ndiff == 2:
        _central_diff = central_diff
    elif ndiff == 4:
        _central_diff = central_diff_4thorder
    dudx = _central_diff(u, x_1D, xaxis, broadX=True)
    dvdy = _central_diff(v, y_1D, yaxis, broadX=True)
    div = dudx + dvdy
    return div

def vorticity(u, v, x_1D, y_1D, xaxis = -1, yaxis = -2, ndiff = 2):
    if ndiff == 2:
        _central_diff = central_diff
    elif ndiff == 4:
        _central_diff = central_diff_4thorder
    dudy = _central_diff(u, y_1D, yaxis, broadX=True)
    dvdx = _central_diff(v, x_1D, xaxis, broadX=True)
    vor = - dudy + dvdx
    return vor

def shearing_deformation(u, v, x_1D, y_1D, xaxis = -1, yaxis = -2, ndiff = 2):
    if ndiff == 2:
        _central_diff = central_diff
    elif ndiff == 4:
        _central_diff = central_diff_4thorder
    dudy = _central_diff(u, y_1D, yaxis, broadX=True)
    dvdx = _central_diff(v, x_1D, xaxis, broadX=True)
    shd = dudy + dvdx
    return shd

def stretching_deformation(u, v, x_1D, y_1D, xaxis = -1, yaxis = -2, ndiff = 2):
    if ndiff == 2:
        _central_diff = central_diff
    elif ndiff == 4:
        _central_diff = central_diff_4thorder
    dudx = _central_diff(u, x_1D, xaxis, broadX=True)
    dvdy = _central_diff(v, y_1D, yaxis, broadX=True)
    std = dudx - dvdy
    return std

def gradient(var, x_1D, y_1D, xaxis = -1, yaxis = -2, ndiff = 2):
    if ndiff == 2:
        _central_diff = central_diff
    elif ndiff == 4:
        _central_diff = central_diff_4thorder
    gradient_y = _central_diff(var, y_1D, yaxis, broadX=True)
    gradient_x = _central_diff(var, x_1D, xaxis, broadX=True)
    return gradient_x, gradient_y

def frontal_variable(vorticity, temperature_gradient_magnitude):
    """F^*=zeta_p|Nabla(T_p)| \n
    zeta_p: the isobaric relative vorticity\n
    Nabla(T_p): horizontal temperature gradient on a pressure surface\n
    please check methodology of Parfitt, R., A.Czaja, and H.Seo (2017), A simple diagnostic for the detection of atmospheric fronts, Geophys. Res. Lett., 44, 4351–4358, doi:10.1002/2017GL073662.\n
    can also replace T_p by \\theta_e_p (temperature -> equivalent potential temperature)\n
    (suggested by Cornejo, I. C., A. K. Rowe, K. L. Rasmussen, and J. C. DeHart, 2024: Orographic Controls on Extreme Precipitation Associated with a Mei-Yu Front. Mon. Wea. Rev., 152, 531–551, https://doi.org/10.1175/MWR-D-23-0170.1.)
    Args:
        vorticity (float): standard units
        temperature_gradient_magnitude (float): standard units
        return (float): standard units
    """
    return vorticity * temperature_gradient_magnitude

def frontal_diagnostic(frontal_variable, latitude):
    """F=F^*/(f|Nabla T|_0)\n
    |Nabla T|_0=0.45 K / (100 km)\n
    Args:
        frontal_variable (float): standard units
        latitude (float): in degree
        return (float): no units
    """
    t_gradient_0 = 0.45 / 100 / 1000
    latitude_rad = latitude / 180 * np.pi
    f = constants.f(latitude_rad)
    return frontal_variable / f / t_gradient_0

def bouyancy_by_virtual_potential_temperature(theta_v, theta_v_env, q_h = 0, q_h_env = 0):
    """calculate bounyancy

    Args:
        theta_v (float): virtual potential temperature (K)
        theta_v_env (_type_): environment virtual potential temperature (K)
        q_h (float, optional): hydrometer mixing ratio (kg/kg; including ice, rain and cloud). Defaults to 0.
        q_h_env (float, optional): environment hydrometer mixing ratio (kg/kg; including ice, rain and cloud). Defaults to 0.
    """
    g = constants.g
    if len(theta_v_env.shape) == 1:
        theta_v_env = broadcast_to_high(theta_v_env, theta_v.shape)
    if isinstance(q_h_env, np.ndarray):
        if len(q_h_env.shape) == 1:
            q_h_env = broadcast_to_high(q_h_env, theta_v.shape)
    B = g * ((theta_v - theta_v_env) / theta_v_env - (q_h - q_h_env))
    return B


def cold_pool_strength_height(B, z, CPH_threshold=-0.005, *, extend_to_surface=False):
    """Return C (m/s) and H (m MSL), both (ny, nx).

    B (m/s²) has shape (nz, ny, nx). z (m MSL) is (nz,) or B.shape.
    Use the surface-connected run of B <= CPH_threshold. If the run
    reaches the data top, truncate there. A missing B before the first
    threshold exceedance makes both outputs NaN. No cold pool gives zeros.
    Set extend_to_surface=True to hold B[0] constant from 0 to z[0].
    """
    B = np.asarray(B)
    z = np.asarray(z, dtype=float)
    if z.shape == (B.shape[0],):
        z = broadcast_to_high(z, B.shape)
    if not np.isfinite(CPH_threshold) or CPH_threshold > 0:
        raise ValueError("CPH_threshold must be finite and <= 0")

    dz = np.diff(z, axis=0)
    if not np.isfinite(z).all() or (dz <= 0).any() or (z[0] < 0).any():
        raise ValueError("z must be finite, nonnegative and strictly increasing")
    if not extend_to_surface and (z[0] != 0).any():
        raise ValueError("Start z at 0 m AGL or set extend_to_surface=True")

    # Keep only the contiguous cold layers starting at the bottom.
    finite = np.isfinite(B)
    inside = np.logical_and.accumulate(finite & (B <= CPH_threshold), axis=0)
    n = inside.sum(axis=0)

    def pick(a, k):
        return np.take_along_axis(a, k[None], axis=0)[0]

    H = pick(np.broadcast_to(z, B.shape), np.maximum(n - 1, 0))
    H = np.where(n > 0, H, 0.0)
    missing = ~pick(finite, np.minimum(n, B.shape[0] - 1))

    # The upper endpoint must be inside. Factor 2 cancels trapezoid 1/2.
    area2 = np.zeros(inside[1:].shape, dtype=float)
    np.add(B[:-1], B[1:], out=area2, where=inside[1:], dtype=float)
    area2 *= dz
    integral2 = area2.sum(axis=0)
    if extend_to_surface:
        integral2 += 2 * z[0] * np.where(inside[0], B[0], 0.0)

    C = np.sqrt(-integral2)
    return np.where(missing, np.nan, C), np.where(missing, np.nan, H)