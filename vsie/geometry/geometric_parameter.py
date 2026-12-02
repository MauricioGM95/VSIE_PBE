"""
Module has the function for working with heterogeneous parameters in the intermediate domain.
"""

import numpy as np 
import numba as nb
import trimesh

@nb.njit(fastmath=True)
def Linarg(position,centroid_surface, search_radius):
    """
    Linarg accelerated with Numba.
    """
    diff = np.ones(len(centroid_surface))*(search_radius)
    for i in range(len(centroid_surface)):
        x0 = position[0]-centroid_surface[i][0]
        if abs(x0)<search_radius:
            y0 = position[1]-centroid_surface[i][1]
            if abs(y0)<search_radius:
                z0 = position[2]-centroid_surface[i][2]
                if abs(z0)<search_radius: 
                    diff[i] = np.sqrt(x0**2+y0**2+z0**2)
    return diff   

def xi_function(int_surface, ext_surface, position, repetition):
    """
    Calculation of the parameter xi in a voxel.

    Parameters
    -----------
    int_surface: np.ndarray
        A grid containing the center of the voxels of the interior surface mesh.
        The shape is N X 1, with N the number of voxels in the interior surface mesh.
    ext_surface: np.ndarray
        A grid containing the center of the voxels of the exterior surface mesh.
        The shape is N X 1, with N the number of voxels in the exterior surface mesh.
    position: np.ndarray 
        Positions where the voxel is located.
        The shape is 3 x 1.
    repetition: float
        Repetition of the calculations for the parameter xi.

    Returns
    --------
    xi: float
        Parameter xi in a voxel.
    """
    
    int_centroid_surface = int_surface.mesh
    ext_centroid_surface = ext_surface.mesh
    int_diff = Linarg(position,int_centroid_surface,search_radius=3.5) 
    ext_diff = Linarg(position,ext_centroid_surface,search_radius=3.5)  
    int_index = np.argsort(int_diff)[:repetition]
    ext_index = np.argsort(ext_diff)[:repetition] 
    xi_0 = 0
    for i in range(repetition):
        if int_diff[int_index[0]]<ext_diff[ext_index[0]]:
            new_int_index = int_index[i]
            new_ext_index = ext_index[0]
        else:
            new_ext_index = ext_index[i]
            new_int_index = int_index[0]
        aux_num = np.dot((int_centroid_surface[new_int_index]-position),(ext_centroid_surface[new_ext_index]-int_centroid_surface[new_int_index]))
        aux_den = np.linalg.norm(ext_centroid_surface[new_ext_index]-int_centroid_surface[new_int_index], axis=0)**2
        aux = -aux_num/aux_den
        if aux>=1:
            aux = 1
        elif aux<=0:
            aux = 0    
        xi_0 = xi_0+aux 
    xi = xi_0/repetition   
    return xi   

def grad_xi_function(int_surface, ext_surface, position, repetition, direction):
    """
    Calculation of the gradient of parameter xi in a voxel.

    Parameters
    -----------
    int_surface: np.ndarray
        A grid containing the center of the voxels of the interior surface mesh.
        The shape is N X 1, with N the number of voxels in the interior surface mesh.
    ext_surface: np.ndarray
        A grid containing the center of the voxels of the exterior surface mesh.
        The shape is N X 1, with N the number of voxels in the exterior surface mesh.
    position: np.ndarray 
        Positions where the voxel is located.
        The shape is 3 x 1.
    repetition: float
        Repetition of the calculations for the gradient of parameter xi.
    direction: string
        Direction of the gradient in space, whether it be x, y or z.

    Returns
    --------
    dxi: float
        Gradient of parameter xi in a voxel.
    """
    int_centroid_surface = int_surface.mesh
    ext_centroid_surface = ext_surface.mesh
    int_diff = Linarg(position,int_centroid_surface,search_radius=3.5) 
    ext_diff = Linarg(position,ext_centroid_surface,search_radius=3.5)  
    int_index = np.argsort(int_diff)[:repetition]
    ext_index = np.argsort(ext_diff)[:repetition] 
    dxi_0 = 0
    if direction=='x':
        d_position = np.array([1,0,0])
    elif direction=='y':
        d_position = np.array([0,1,0])
    elif direction=='z':
        d_position = np.array([0,0,1])          
    for i in range(repetition):
        if int_diff[int_index[0]]<ext_diff[ext_index[0]]:
            new_int_index = int_index[i]
            new_ext_index = ext_index[0]
        else:
            new_ext_index = ext_index[i]
            new_int_index = int_index[0]
        aux_num = np.dot(-d_position,(ext_centroid_surface[new_ext_index]-int_centroid_surface[new_int_index]))
        aux_den = np.linalg.norm(ext_centroid_surface[new_ext_index]-int_centroid_surface[new_int_index], axis=0)**2
        dxi_0 = dxi_0-aux_num/aux_den 
    dxi = dxi_0/repetition   
    return dxi   

    