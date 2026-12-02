"""
Module has the function to calculate the VSIE operators for potential.
"""

import numpy as _np
from numba import jit, prange
from vsie.operators.utils import _norm, _dot

@jit(nopython=True, parallel=True)
def _njit_single_layer_potential(space, dom, weights, u, alpha, beta, kappa, resolution, quad):
    '''
    Evaluates the Single Layer Potential.
    Accelerated with numba.

    Parameters
    -----------
    space: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    dom: np.ndarray
        Centers of the voxels of the solved domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    weights: np.ndarray
        Volume of each voxel.
        The shape is N1 x 1.
    u: np.ndarray
        Values of the function u in the center of the voxels.
        The shape is N1 x 1.
    alpha: np.ndarray
        Values of the function alpha in the center of the voxels.
        The shape is N1 x 1.
    beta: np.ndarray
        Values of the function beta in the center of the voxels.
        The shape is N1 x 1.
    kappa: float
        Exterior kappa.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    '''
    n_vox_dom = len(dom)
    n_vox = len(space)
    U = _np.zeros(n_vox, dtype=_np.float64)
    dx, dy, dz = resolution 
    for i in prange(n_vox):
        for j in range(n_vox_dom):
            sum_quad = 0
            for k1 in range(quad):
                for k2 in range(quad):
                    for k3 in range(quad):
                        vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad  
                        ri_a_rjk = space[i] - (dom[j]+vector_k)
                        norm_k = _norm(ri_a_rjk)            
                        sum_quad += (1/(quad**3)) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*norm_k) * (-beta[j] + kappa**2*alpha[j]) * u[j]
            U[i] += sum_quad                        
    return U


@jit(nopython=True, parallel=True)
def _njit_single_layer_potential_in_bem(space, dom, weights, normals, u, kappa, mu, mu_2, mu_argument, resolution, quad):
    '''
    Evaluates the Single Layer Potential in BEM.
    Accelerated with numba.

    Parameters
    -----------
    space: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    dom: np.ndarray
        Centers of the voxels of the solved domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    weights: np.ndarray
        Volume of each voxel.
        The shape is N1 x 1.
    normals: np.ndarray
        Unitary direction of the normal vector in each cell of the surface.
        The direction must be pointing outwards.
        The shape is N1 x 3, with N1 the number of surface cells.
    u: np.ndarray
        Values of the function u in the center of the voxels.
        The shape is N1 x 1.
    kappa: float
        Exterior kappa.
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
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    '''
    n_vox_dom = len(dom)
    n_vox = len(space)
    U = _np.zeros(n_vox, dtype=_np.float64)
    for i in prange(n_vox):
        for j in range(n_vox_dom):
            if quad == False:
                ri_a_rj = space[i] - dom[j] 
                norm = _norm(ri_a_rj)
                if mu_argument == True:
                    U[i] += weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm) * u[j] * mu[j] * mu_2[j]
                else:
                    U[i] += weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm) * u[j]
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
                        ri_a_rjk = space[i] - (dom[j]+vector)
                        norm_k = _norm(ri_a_rjk)
                        if mu_argument == True:
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa * norm_k) / (4*_np.pi * norm_k) * u[j] * mu[j]* mu_2[j]
                        else:
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa * norm_k) / (4*_np.pi * norm_k) * u[j]
                U[i] += sum_quad
  
    return U

@jit(nopython=True, parallel=True)
def _njit_double_layer_potential(space, dom, normals, weights, u, diff_alpha, kappa, resolution, quad):
    '''
    Evaluates the Double Layer Potential.
    Accelerated with numba.

    Parameters 
    -----------
    space: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    dom: np.ndarray
        Centers of the voxels of the solved domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    normals: np.ndarray
        Unitary direction of the normal vector in each cell of the surface.
        The direction must be pointing outwards.
        The shape is N1 x 3, with N1 the number of surface cells.
    weights: np.ndarray
        Volume of each voxel.
        The shape is N1 x 1.
    u: np.ndarray
        Values of the function u in the center of the voxels.
        The shape is N1 x 1.
    diff_alpha: np.ndarray
        Values of the jump of alpha at the surface.
        The shape is N1 x 1.
    kappa: float
        Exterior kappa.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
    '''

    n_vox_dom = len(dom)
    n_vox = len(space)
    U = _np.zeros(n_vox, dtype=_np.float64)
    for i in prange(n_vox):
        for j in range(n_vox_dom):
            if quad == False:
                ri_a_rj = space[i] - dom[j] 
                norm = _norm(ri_a_rj)
                normal_dot = _dot(ri_a_rj, normals[j])
                U[i] += weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm**2) * (kappa + 1/norm)\
                     * normal_dot * u[j] * diff_alpha[j]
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
                        ri_a_rjk = space[i] - (dom[j]+vector)
                        norm_k = _norm(ri_a_rjk)
                        normal_dot = _dot(ri_a_rjk, normals[j])
                        sum_quad += (1/9) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*(norm_k**2))\
                                            * (1/norm_k + kappa) * normal_dot * u[j] * diff_alpha[j]
                U[i] += sum_quad
    return U

@jit(nopython=True, parallel=True)
def _njit_double_layer_potential_in_bem(space, dom, normals, weights, u, kappa, mu, mu_argument, resolution, quad):
    '''
    Evaluates the Double Layer Potential in BEM.
    Accelerated with numba.

    Parameters 
    -----------
    space: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    dom: np.ndarray
        Centers of the voxels of the solved domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    normals: np.ndarray
        Unitary direction of the normal vector in each cell of the surface.
        The direction must be pointing outwards.
        The shape is N1 x 3, with N1 the number of surface cells.
    weights: np.ndarray
        Volume of each voxel.
        The shape is N1 x 1.
    u: np.ndarray
        Values of the function u in the center of the voxels.
        The shape is N1 x 1.
    kappa: float
        Exterior kappa.
    mu: np.ndarray
        Values of mu in the voxels.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
    '''

    n_vox_dom = len(dom)
    n_vox = len(space)
    U = _np.zeros(n_vox, dtype=_np.float64)
    for i in prange(n_vox):
        for j in range(n_vox_dom):
            if quad == False:
                ri_a_rj = space[i] - dom[j] 
                norm = _norm(ri_a_rj)
                normal_dot = _dot(ri_a_rj, normals[j])
                if mu_argument == True:
                    U[i] += weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm**2) * (kappa + 1/norm)\
                         * normal_dot * u[j] *mu[j]
                else:
                    U[i] += weights[j] * _np.exp(-kappa*norm)/(4*_np.pi*norm**2) * (kappa + 1/norm)\
                         * normal_dot * u[j]                   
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
                        ri_a_rjk = space[i] - (dom[j]+vector)
                        norm_k = _norm(ri_a_rjk)
                        normal_dot = _dot(ri_a_rjk, normals[j])
                        if mu_argument == True:
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*(norm_k**2))\
                                            * (1/norm_k + kappa) * normal_dot * u[j] *mu[j]
                        else:
                            sum_quad += (1/9) * weights[j] * _np.exp(-kappa*norm_k)/(4*_np.pi*(norm_k**2))\
                                            * (1/norm_k + kappa) * normal_dot * u[j] 
                U[i] += sum_quad
                    
    return U

@jit(nopython=True, parallel=True)
def _njit_ad_double_layer_potential(space, dom, weights, u, grad_alpha, kappa, resolution, quad):
    '''
    Evaluates the Adjoint Double Layer Potential.
    Accelerated with numba.

    Parameters
    -----------
    space: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    dom: np.ndarray
        Centers of the voxels of the solved domain in order.
        The shape is N1 x 3, with N1 the number of voxels.
    weights: np.ndarray
        Volume of each voxel.
        The shape is N1 x 1.
    u: np.ndarray
        Values of the function u in the center of the voxels.
        The shape is N1 x 1.
    grad_alpha: np.ndarray
        Values of the gradient of alpha in the voxels.
        The shape is N1 x 3.
    kappa: float
        Exterior kappa.
    resolution: np.ndarray 
        The length of the used to divide the bounding box 
        in the 3 directions. The shape is 3 x 1.
    quad: float
        Quadrature of voxel. 1 for simple quadrature.

    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    '''

    n_vox_dom = len(dom)  
    n_vox = len(space)
    U = _np.zeros(n_vox, dtype=_np.float64)
    dx, dy, dz = resolution 
    for i in prange(n_vox):
        for j in range(n_vox_dom):
            sum_quad = 0
            for k1 in range(quad):
                for k2 in range(quad):
                    for k3 in range(quad):
                        vector_k = -_np.array([dx,dy,dz])/2 +_np.array([dx,dy,dz])/(2*quad) +_np.array([dx*k1,dy*k2,dz*k3])/quad 
                        ri_a_rjk = space[i] - (dom[j]+vector_k)
                        norm_k = _norm(ri_a_rjk)  
                        aux = weights[j] * (_np.exp(-kappa*norm_k) / (4*_np.pi * norm_k**2))*(-kappa - 1/norm_k)     
                        sum_quad += (1/(quad**3)) * aux * (ri_a_rjk[0]*grad_alpha[j][0] + ri_a_rjk[1]*grad_alpha[j][1] \
                                        + ri_a_rjk[2]*grad_alpha[j][2]) * u[j]
            U[i] += sum_quad   
    return U

def single_layer_potential(coordinates, solution, subdomain, quad):
    """
    Evaluates the Single Layer Potential.

    Parameters
    -----------
    coordinates: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    solution: np.ndarray
        Values of the solution at the center of the voxels.
        The shape is N1 x 1.
    subdom: Subdomain
        Subdomain object with the properties of the subdomain of the solved solution
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    """
    return _njit_single_layer_potential(coordinates, subdomain.mesh, subdomain.volumes, 
                                        solution, subdomain.alpha, subdomain.beta, 
                                        subdomain.problem.ext_kappa, subdomain.resolution, quad)

def single_layer_potential_in_bem(coordinates, solution, subdomain, kappa, mu_argument, quad):
    """
    Evaluates the Single Layer Potential in BEM.

    Parameters
    -----------
    coordinates: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    solution: np.ndarray
        Values of the solution at the center of the voxels.
        The shape is N1 x 1.
    subdom: Subdomain
        Subdomain object with the properties of the subdomain of the solved solution
    kappa: float
        Exterior kappa.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    """
    return _njit_single_layer_potential_in_bem(coordinates, subdomain.mesh, subdomain.volumes, subdomain.normals, 
                                        solution, kappa, subdomain.mu, subdomain.mu_2, mu_argument, subdomain.resolution, quad)

def double_layer_potential(coordinates, solution, subdomain, quad):
    """
    Evaluates the Double Layer Potential.

    Parameters
    -----------
    coordinates: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    solution: np.ndarray
        Values of the solution at the center of the voxels.
        The shape is N1 x 1.
    subdom: Surfdomain
        Surfdomain object with the properties of the subdomain of the solved solution
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    """
    return _njit_double_layer_potential(coordinates, subdomain.mesh, subdomain.normals, 
                                        subdomain.volumes, solution, subdomain.diff_alpha, 
                                        subdomain.problem.ext_kappa, subdomain.resolution, quad)

def double_layer_potential_in_bem(coordinates, solution, subdomain,  kappa, mu_argument, quad):
    """
    Evaluates the Double Layer Potential in BEM.

    Parameters
    -----------
    coordinates: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    solution: np.ndarray
        Values of the solution at the center of the voxels.
        The shape is N1 x 1.
    subdom: Surfdomain
        Surfdomain object with the properties of the subdomain of the solved solution
    kappa: float
        Exterior kappa.
    mu_argument: boolean
        Includes the evaluation of mu in the result.
    quad: boolean
        Cubic quadrature of voxel, otherwise simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    """
    return _njit_double_layer_potential_in_bem(coordinates, subdomain.mesh, subdomain.normals, 
                                        subdomain.volumes, solution,  kappa, subdomain.mu, mu_argument, subdomain.resolution, quad)

def ad_double_layer_potential(coordinates, solution, subdomain, quad):
    """
    Evaluates the Adjoint Double Layer Potential.

    Parameters
    -----------
    coordinates: np.ndarray
        Points of the space to evaluate in order.
        The shape is N x 3, with N the number of points.
    solution: np.ndarray
        Values of the solution at the center of the voxels.
        The shape is N1 x 1.
    subdom: Subdomain
        Subdomain object with the properties of the subdomain of the solved solution
    quad: float
        Quadrature of voxel. 1 for simple quadrature.
        
    Returns
    --------
    U: np.ndarray
        Values of the operator in each point of the space.
        The shape is N x 1.
    """
    return _njit_ad_double_layer_potential(coordinates, subdomain.mesh, subdomain.volumes, 
                                        solution, subdomain.alpha_gradient, 
                                        subdomain.problem.ext_kappa, subdomain.resolution, quad)