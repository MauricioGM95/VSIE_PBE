"""
Module has the function to calculate the VSIE operators for cross interactions.
"""

import numpy as _np
from numba import jit, prange
from vsie.operators.utils import _norm, _dot

@jit(nopython=True, parallel=True)
def _njit_cross_single_layer(kappa, dom, codom, alphacod, betacod, weights, resolution, quad):
    """
    The Single Layer Volume Integral Operator for disjoint domain and range geometry.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    alphacod: np.ndarray
        Values of alpha in the voxels of codomain.
    betacod: np.ndarray
        Values of beta in the voxels of codomain.
    weights: np.ndarray 
        Volume of each voxel of the codomain. 
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N1 x N2.
    """
    n_vox_codom = len(codom)
    n_vox_dom = len(dom)
    b_matrix = _np.zeros((n_vox_dom,n_vox_codom), dtype=_np.float64)
    dx, dy, dz = resolution 
    for i in prange(n_vox_dom):
        for j in range(n_vox_codom):
            sum_quad = 0
            for k1 in range(quad):
                for k2 in range(quad):
                    for k3 in range(quad):
                        vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad 
                        ri_a_rjk = dom[i] - (codom[j]+vector_k)
                        norm_k = _norm(ri_a_rjk)     
                        sum_quad += (1/(quad**3)) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*norm_k) * (-betacod[j] + kappa**2*alphacod[j]) 
            b_matrix[i, j] += sum_quad   
    return b_matrix

@jit(nopython=True, parallel=True)
def _njit_cross_single_layer_in_bem(kappa, dom, codom, weights, mu, mu_2, mu_argument):
    """
    The Single Layer Surfice Integral Operator in BEM for disjoint domain and range geometry.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    weights: np.ndarray 
        Volume of each voxel of the codomain. 
    mu: np.ndarray
        Values of mu in the voxels.
    mu_2: np.ndarray
        Values of mu_2 in the voxels.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N1 x N2.
    """
    n_vox_codom = len(codom)
    n_vox_dom = len(dom)
    b_matrix = _np.zeros((n_vox_dom,n_vox_codom), dtype=_np.float64)
    for i in prange(n_vox_dom):
        for j in range(n_vox_codom):
            ri_a_rj = dom[i] - codom[j]
            norm = _norm(ri_a_rj)
            b_matrix[i,j] = weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm)
            if mu_argument == True:
                b_matrix[i, j] = b_matrix[i, j] * mu[j] * mu_2[j] 
    return b_matrix


@jit(nopython=True, parallel=True)
def _njit_cross_double_layer(kappa, dom, codom, normals, diff_alpha, weights):
    """
    Double Layer Volume Integral Operator for cross interactions between
    disjoint domain and range space.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    diff_alpha: np.ndarray
        Values of the jump of alpha at the surface.
        The shape is N1 x 1.
    weights: np.ndarray 
        Volume of each voxel of the codomain. 

    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N1 x N2.
    """
    n_vox_dom = len(dom)
    n_vox_codom = len(codom)
    d_matrix = _np.zeros((n_vox_dom,n_vox_codom), dtype=_np.float64)
    for i in prange(n_vox_dom):
        for j in range(n_vox_codom):
            ri_a_rj = dom[i] - codom[j]
            norm = _norm(ri_a_rj)
            normal_dot = _dot(ri_a_rj, normals[j])
            d_matrix[i,j] = weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*(norm**2))*\
                            (1/norm + kappa) * normal_dot
            d_matrix[i,j] = diff_alpha[j] * d_matrix[i, j]
    return d_matrix
    
@jit(nopython=True, parallel=True)
def _njit_cross_double_layer_in_bem(kappa, dom, codom, normals, weights, mu, mu_argument):
    """
    Double Layer Surfice Integral Operator in BEM for cross interactions between
    disjoint domain and range space.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    weights: np.ndarray 
        Volume of each voxel of the codomain. 
    mu: np.ndarray
        Values of mu in the voxels.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
        
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N1 x N2.
    """
    n_vox_dom = len(dom)
    n_vox_codom = len(codom)
    d_matrix = _np.zeros((n_vox_dom,n_vox_codom), dtype=_np.float64)
    for i in prange(n_vox_dom):
        for j in range(n_vox_codom):
            ri_a_rj = dom[i] - codom[j]
            norm = _norm(ri_a_rj)
            normal_dot = _dot(ri_a_rj, normals[j])
            d_matrix[i,j] = weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*(norm**2))*\
                            (1/norm + kappa) * normal_dot
            if mu_argument == True:
                d_matrix[i, j] = d_matrix[i, j] * mu[j] 
    return d_matrix

    
@jit(nopython=True, parallel=True)
def _njit_cross_ad_double_layer(kappa, dom, codom, grad_alpha, weights, resolution, quad):
    """
    Adjoint Double Layer Volume Integral Operator for cross interaction.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    codom: np.ndarray
        Centers of the voxels of the range in order.
        The shape is N2 x 3, with N2 the number of voxels.
    grad_alpha: np.ndarray
        Values of the gradient of alpha in the voxels of codomain.
    weights: np.ndarray 
        Volume of each voxel of the codomain. 
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N x N.
    """
    n_vox_dom = dom.shape[0]
    n_vox_codom = codom.shape[0]
    c_matrix = _np.zeros((n_vox_dom,n_vox_codom), dtype=_np.float64)
    dx, dy, dz = resolution 

    for i in prange(n_vox_dom):
        for j in range(n_vox_codom):
            sum_quad = 0
            for k1 in range(quad):
                for k2 in range(quad):
                    for k3 in range(quad):
                        vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad 
                        ri_a_rjk = dom[i] - (codom[j]+vector_k)
                        norm_k = _norm(ri_a_rjk)     
                        aux = weights[j] * (_np.exp(-kappa*norm_k) / (4*_np.pi * norm_k**2))*(-kappa - 1/norm_k)     
                        sum_quad += (1/(quad**3)) * aux * (ri_a_rjk[0]*grad_alpha[j][0] + ri_a_rjk[1]*grad_alpha[j][1] \
                                    + ri_a_rjk[2]*grad_alpha[j][2])
            c_matrix[i, j] += sum_quad   
    return c_matrix

def cross_single_layer(domain, codomain, quad):
    """
    The Single Layer Volume Integral Operator for disjoint domain and range geometry.

    Parameters
    -----------
    domain: Subdomain
        Subdomain object with the domain geometry.
    codomain: Subdomain
        Subdomain object with the codomain geometry.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N1 x N2.
    """
    kappa = domain.problem.ext_kappa
    dom = domain.mesh
    codom = codomain.mesh
    alphacod = codomain.alpha
    betacod = codomain.beta
    weights = codomain.volumes
    resolution = codomain.resolution 

    b_matrix = _njit_cross_single_layer(kappa, dom, codom, alphacod, betacod, weights, resolution, quad)

    return b_matrix 

def cross_single_layer_in_bem(domain, codomain, mu_argument):
    """
    The Single Layer Surfice Integral Operator in BEM for disjoint domain and range geometry.

    Parameters
    -----------
    domain: Subdomain
        Subdomain object with the domain geometry.
    codomain: Subdomain
        Subdomain object with the codomain geometry.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N1 x N2.
    """
    kappa = domain.problem.ext_kappa
    dom = domain.mesh
    codom = codomain.mesh
    weights = codomain.volumes
    mu = codomain.mu
    mu_2 = codomain.mu_2

    b_matrix = _njit_cross_single_layer_in_bem(kappa, dom, codom, weights, mu, mu_2, mu_argument)

    return b_matrix 

def cross_double_layer(domain, codomain):
    """
    Double Layer Volume Integral Operator for cross interactions between
    disjoint domain and range space.

    Parameters
    -----------
    domain: Subdomain
        Subdomain object with the domain geometry.
    codomain: Subdomain
        Subdomain object with the codomain geometry.
    
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N1 x N2.
    """
    kappa = domain.problem.ext_kappa
    dom = domain.mesh
    codom = codomain.mesh
    normals = codomain.normals
    diff_alpha = codomain.diff_alpha
    weights = codomain.volumes

    d_matrix = _njit_cross_double_layer(kappa, dom, codom, normals, diff_alpha, weights)

    return d_matrix    

def cross_double_layer_in_bem(domain, codomain, mu_argument):
    """
    Double Layer Surfice Integral Operator in BEM for cross interactions between
    disjoint domain and range space.

    Parameters
    -----------
    domain: Subdomain
        Subdomain object with the domain geometry.
    codomain: Subdomain
        Subdomain object with the codomain geometry.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
        
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N1 x N2.
    """
    kappa = domain.problem.ext_kappa
    dom = domain.mesh
    codom = codomain.mesh
    normals = codomain.normals
    weights = codomain.volumes
    mu = codomain.mu

    d_matrix = _njit_cross_double_layer_in_bem(kappa, dom, codom, normals, weights, mu, mu_argument)

    return d_matrix    

def cross_ad_double_layer(domain, codomain, quad):
    """
    Adjoint Double Layer Volume Integral Operator for cross interaction.

    Parameters
    -----------
    domain: Subdomain
        Subdomain object with the domain geometry.
    codomain: Subdomain
        Subdomain object with the codomain geometry.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N1 x N2.
    """
    kappa = domain.problem.ext_kappa
    dom = domain.mesh
    codom = codomain.mesh
    grad_alpha = codomain.alpha_gradient
    weights = codomain.volumes
    resolution = codomain.resolution 

    c_matrix = _njit_cross_ad_double_layer(kappa, dom, codom, grad_alpha, weights, resolution, quad)

    return c_matrix 
