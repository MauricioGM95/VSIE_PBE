"""
Module has the function to calculate the VSIE operators for self interactions.
"""

import numpy as _np
from numba import jit, prange
from vsie.operators.utils import _norm, _dot

_np.seterr(all='ignore')

@jit(nopython=True, parallel=True)
def _njit_single_layer(kappa, dom, alpha, beta, weights, resolution, quad):
    """
    Calculates Single Layer Volume Integral Operator for the same domain.
    Accelerated with Numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    alpha: np.ndarray
        Values of alpha in the voxels.
    beta: np.ndarray
        Values of beta in the voxels.
    weights: np.ndarray 
        Volume of each voxel. 
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.

    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """
    n_vox = dom.shape[0]
    b_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)
    dx, dy, dz = resolution 
    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                r_self = (3/(4*_np.pi) * weights[j])**(1/3)
                if kappa == 0:
                    self = 0.5*r_self**2
                else:
                    self = (-1/kappa**2 - r_self/kappa)*_np.exp(-kappa*r_self) + 1/kappa**2
                b_matrix[i, j] = (-beta[j] + kappa**2*alpha[j]) * self
            else:                            
                sum_quad = 0
                for k1 in range(quad):
                    for k2 in range(quad):
                        for k3 in range(quad):
                            vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad 
                            ri_a_rjk = dom[i] - (dom[j]+vector_k)
                            norm_k = _norm(ri_a_rjk)     
                            sum_quad += (1/(quad**3)) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*norm_k) * (-beta[j] + kappa**2*alpha[j]) 
            b_matrix[i, j] += sum_quad   
    return b_matrix

@jit(nopython=True, parallel=True)
def _njit_single_layer_in_bem(kappa, dom, weights, normals, mu, mu_2, mu_argument, resolution, quad):
    """
    Calculates Single Layer Surfice Integral Operator in BEM for the same domain.
    Accelerated with Numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N x 3, with N the number of voxels.
    weights: np.ndarray 
        Volume of each voxel. 
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    mu: np.ndarray
        Values of mu in the voxels.
    mu_2: np.ndarray
        Values of mu_2 in the voxels.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """
    
    n_vox = dom.shape[0]
    b_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64) 
    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                r_self = (1/(_np.pi) * weights[j])**(1/2)
                if kappa == 0:
                    self = r_self/2
                else:
                    self = (1/(2*kappa))*(1-_np.exp(-kappa*r_self))  
                b_matrix[i, j] = self
            else:
                if quad == False:
                    ri_a_rj = dom[i] - dom[j]
                    norm = _norm(ri_a_rj)
                    b_matrix[i, j] = weights[j] * _np.exp(-kappa * norm) / (4*_np.pi * norm)
                else:
                    dx, dy, dz = resolution
                    if (normals[j])[0] != 0: 
                        v1, v2 = _np.array([0, dy/3, 0]), _np.array([0, 0, dz/3])
                    elif (normals[j])[1] != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, 0, dz/3])      
                    elif (normals[j][2]) != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, dy/3, 0])
                    sum_quad = 0
                    for k1 in range(3):
                        for k2 in range(3):
                            vector = v1*(k1-1)+v2*(k2-1) 
                            ri_a_rjk = dom[i] - (dom[j]+vector)
                            norm_k = _norm(ri_a_rjk)
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa * norm_k) / (4*_np.pi * norm_k)
                    b_matrix[i, j] = sum_quad     
            if mu_argument == True:
                b_matrix[i, j] = b_matrix[i, j] * mu[j] * mu_2[j]       
    return b_matrix


@jit(nopython=True, parallel=True)
def _njit_double_layer(kappa, dom, normals, diff_alpha, weights, resolution, quad):
    """
    Double Layer Volume Integral Operator for self interactions.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N x 3, with N the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    diff_alpha: np.ndarray
        Values of the jump of alpha at the surface.
    weights: np.ndarray 
        Volume of each voxel. 
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
    
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """
    n_vox = len(dom)
    d_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)

    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                d_matrix[i,j] = 0
            else:
                if quad == False:
                    ri_a_rj = dom[i] - dom[j]
                    norm = _norm(ri_a_rj)
                    normal_dot = _dot(ri_a_rj, normals[j])
                    d_matrix[i,j] = weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*(norm**2))\
                                * (1/norm + kappa) * normal_dot
                    d_matrix[i,j] = diff_alpha[j] * d_matrix[i, j]
                else:
                    dx, dy, dz = resolution
                    if (normals[j])[0] != 0: 
                        v1, v2 = _np.array([0, dy/3, 0]), _np.array([0, 0, dz/3])
                    elif (normals[j])[1] != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, 0, dz/3])      
                    elif (normals[j][2]) != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, dy/3, 0])
                    sum_quad = 0
                    for k1 in range(3):
                        for k2 in range(3):
                            vector = v1*(k1-1)+v2*(k2-1) 
                            ri_a_rjk = dom[i] - (dom[j]+vector)
                            norm_k = _norm(ri_a_rjk)
                            normal_dot = _dot(ri_a_rjk, normals[j])
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*(norm_k**2))\
                                        * (1/norm_k + kappa) * normal_dot
                    d_matrix[i, j] = sum_quad * diff_alpha[j]     
    return d_matrix

@jit(nopython=True, parallel=True)
def _njit_double_layer_in_bem(kappa, dom, normals, weights, mu, mu_argument, resolution, quad):
    """
    Double Layer Surfice Integral Operator in BEM for self interactions.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N x 3, with N the number of voxels.
    normals: np.ndarray
        Directions of the normal vectors in each cell of the surface.
    weights: np.ndarray 
        Volume of each voxel. 
    mu: np.ndarray
        Values of mu in the voxels.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.

    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """
    n_vox = len(dom)
    d_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)

    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                d_matrix[i,j] = 0
            else:
                if quad == False:
                    ri_a_rj = dom[i] - dom[j]
                    norm = _norm(ri_a_rj)
                    normal_dot = _dot(ri_a_rj, normals[j])
                    d_matrix[i,j] = weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*(norm**2))\
                                * (1/norm + kappa) * normal_dot
                else:
                    dx, dy, dz = resolution
                    if (normals[j])[0] != 0: 
                        v1, v2 = _np.array([0, dy/3, 0]), _np.array([0, 0, dz/3])
                    elif (normals[j])[1] != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, 0, dz/3])      
                    elif (normals[j][2]) != 0:
                        v1, v2 = _np.array([dx/3, 0, 0]), _np.array([0, dy/3, 0])
                    sum_quad = 0
                    for k1 in range(3):
                        for k2 in range(3):
                            vector = v1*(k1-1)+v2*(k2-1) 
                            ri_a_rjk = dom[i] - (dom[j]+vector)
                            norm_k = _norm(ri_a_rjk)
                            normal_dot = _dot(ri_a_rjk, normals[j])
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*(norm_k**2))\
                                        * (1/norm_k + kappa) * normal_dot
                    d_matrix[i, j] = sum_quad                     
            if mu_argument == True:
                d_matrix[i, j] = d_matrix[i, j] * mu[j] 
    return d_matrix
    
@jit(nopython=True, parallel=True)
def _njit_ad_double_layer(kappa, dom, grad_alpha, weights, resolution, quad):
    """
    Adjoint Double Layer Volume Integral Operator for self interaction.
    Accelerated with numba.

    Parameters
    -----------
    kappa: float
        Exterior kappa.
    dom: np.ndarray
        Centers of the voxels of the space in order.
        The shape is N1 x 3, with N1 the number of voxels.
    grad_alpha: np.ndarray
        Values of the gradient of alpha in the voxels.
    weights: np.ndarray 
        Volume of each voxel. 
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.

    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N1 x N2.
    """
    n_vox = dom.shape[0]
    c_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)
    dx, dy, dz = resolution 
    for i in prange(n_vox):
        for j in range(n_vox):
            if i == j:
                c_matrix[i, j] = 0
            else:                            
                sum_quad = 0
                for k1 in range(quad):
                    for k2 in range(quad):
                        for k3 in range(quad):
                            vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad 
                            ri_a_rjk = dom[i] - (dom[j]+vector_k)
                            norm_k = _norm(ri_a_rjk)     
                            aux = weights[j] * (_np.exp(-kappa*norm_k) / (4*_np.pi * norm_k**2))*(-kappa - 1/norm_k)     
                            sum_quad += (1/(quad**3)) * aux * (ri_a_rjk[0]*grad_alpha[j][0] + ri_a_rjk[1]*grad_alpha[j][1] \
                                        + ri_a_rjk[2]*grad_alpha[j][2])
            c_matrix[i, j] += sum_quad   
    return c_matrix


def mass_matrix(subdomain):
    """
    Mass Matrix in the volume integral formulation.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.

    Returns
    --------
    a_matrix: np.ndarray
        Values of the mass matrix in each voxel.
        The shape is N x N.
    """
    dom = subdomain.mesh
    alpha = subdomain.alpha

    n_vox = dom.shape[0]
    a_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)
    _np.fill_diagonal(a_matrix, alpha + 1)

    return a_matrix

def mass_matrix_in_bem(subdomain, mu_argument):
    """
    Mass Matrix in the BEM formulation.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    mu_argument: boolean
        Includes the evaluation of mu in the result.

    Returns
    --------
    a_matrix: np.ndarray
        Values of the mass matrix in each voxel.
        The shape is N x N.
    """
    dom = subdomain.mesh
    mu = subdomain.mu

    n_vox = dom.shape[0]
    a_matrix = _np.zeros((n_vox,n_vox), dtype=_np.float64)
    if mu_argument == True:
        _np.fill_diagonal(a_matrix, mu/2)
    else:
        _np.fill_diagonal(a_matrix, 1/2)

    return a_matrix

def single_layer(subdomain, quad):
    """
    Single Layer Volume Integral Operator for the same domain.
    Wrapper for the function single_layer.
    Accelerated with Numba.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """

    dom = subdomain.mesh
    alpha = subdomain.alpha
    beta = subdomain.beta
    weights = subdomain.volumes
    resolution = subdomain.resolution 
    kappa = subdomain.problem.ext_kappa

    b_matrix = _njit_single_layer(kappa, dom, alpha, beta, weights, resolution, quad)

    return b_matrix

def single_layer_in_bem(subdomain,kappa,mu_argument,quad):
    """
    Single Layer Surfice Integral Operator in BEM for the same domain.
    Wrapper for the function single_layer.
    Accelerated with Numba.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    kappa: float
        Exterior kappa.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    b_matrix: np.ndarray
        Values of the operator B in each voxel.
        The shape is N x N.
    """

    dom = subdomain.mesh
    normals = subdomain.normals
    weights = subdomain.volumes
    mu = subdomain.mu
    mu_2 = subdomain.mu_2
    resolution = subdomain.resolution 

    b_matrix = _njit_single_layer_in_bem(kappa, dom, weights, normals, mu, mu_2, mu_argument, resolution, quad)

    return b_matrix

    
def double_layer(subdomain, quad):
    """
    Double Layer Volume Integral Operator for self interactions.
    Wrapper for the function double_layer.
    Accelerated with Numba.

    Parameters
    -----------
    subdomain: Surfdomain
        Surfdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """

    dom = subdomain.mesh
    normals = subdomain.normals
    diff_alpha = subdomain.diff_alpha
    weights = subdomain.volumes
    kappa = subdomain.problem.ext_kappa
    resolution = subdomain.resolution 

    d_matrix = _njit_double_layer(kappa, dom, normals, diff_alpha, weights, resolution, quad)

    return d_matrix


def double_layer_in_bem(subdomain,kappa,mu_argument,quad):
    """
    Double Layer Surfice Integral Operator in BEM for self interactions.
    Wrapper for the function double_layer.
    Accelerated with Numba.

    Parameters
    -----------
    subdomain: Surfdomain
        Surfdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    kappa: float
        Exterior kappa.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    d_matrix: np.ndarray
        Values of the operator D in each voxel.
        The shape is N x N.
    """

    dom = subdomain.mesh
    normals = subdomain.normals
    weights = subdomain.volumes
    mu = subdomain.mu
    resolution = subdomain.resolution 

    d_matrix = _njit_double_layer_in_bem(kappa, dom, normals, weights, mu, mu_argument, resolution, quad)

    return d_matrix

def ad_double_layer(subdomain, quad):
    """
    Adjoint Double Layer Volume Integral Operator for self interactions.
    Wrapper for the function ad_double_layer.
    Accelerated with Numba.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain object with the mesh and the alpha values.
        The mesh is a numpy array with the centers of the voxels in order.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.

    Returns
    --------
    c_matrix: np.ndarray
        Values of the operator C in each voxel.
        The shape is N x N.
    """

    dom = subdomain.mesh
    grad_alpha = subdomain.alpha_gradient
    weights = subdomain.volumes
    kappa = subdomain.problem.ext_kappa
    resolution = subdomain.resolution 

    c_matrix = _njit_ad_double_layer(kappa, dom, grad_alpha, weights, resolution, quad)

    return c_matrix
    