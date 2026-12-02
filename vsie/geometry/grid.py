"""
Module has the function to create the domain.
"""

import numpy as np
import trimesh
from scipy.spatial import KDTree
from numba import njit, prange
from vsie.model.problem_electrostatic import Subdomain, SurfDomain

@njit(parallel=True) 
def numba_classify(signed_distances):
    """ This function simply iterates through a list of distances in parallel and labels them. Saves a little bit of memory. """
    label = np.zeros_like(signed_distances, dtype=np.uint8)
    for i in prange(label.shape[0]):
        if signed_distances[i] > 0:
            label[i] = 1
        elif signed_distances[i] < 0:
            label[i] = 0
        else:
            label[i] = -1
    return label

def contains_kdtree(mesh, points, element_diameter, k):
    """
    Alternative to method 'contains' of Trimesh. 
    Uses a KDTree to identify the nearest neighbors and their distances.
    Points that are very close to the mesh are compared with all vertices 
    of the surface mesh and checked with a signed distance approach.

    Args:
        mesh (trimesh.base.Trimesh): Surface mesh. Shape: (m, d), where 'm' is the number of vertices of the mesh and 'd' the dimension.
        points (numpy.ndarray): Voxelized mesh. Shape: (n, d), where 'm' is the number of points of the voxelized mesh and 'd' the dimension.
        element_diameter (float): Element diameter of the surface mesh.
        k (int, optional): Number of nearest neighbors to check. Defaults to 4.

    Returns:
        numpy.ndarray: Mask of shape (n, ). True if the corresponding point is inside the surface mesh.
    """
    m, d = mesh.vertices.shape # vertices shape: m x 3
    n, _ = points.shape # points shape: n x 3
    print(f"m: {m}, n: {n}, d: {d}, k: {k}")

    # Run KDTree to find k-nearest neighbors with their distances:
    tree = KDTree(mesh.vertices) 
    distances, indices = tree.query(points, k=k) # get nearest k points 

    # Calculate dot products with the normal of each vertex of the surface
    dot_products = np.einsum("knd,nkd->nk", points - mesh.vertices[indices.T], mesh.vertex_normals[indices]) # Dot products with vertex normals (inside or outside the mesh?)

    # Classify points based on their dot products (all neighbors must agree):
    classification = np.zeros(n, dtype=np.int8) - 1 # Array initiated with -1
    classification[(dot_products > 0).all(axis=1)] = 0 # Outside the surface mesh
    classification[(dot_products < 0).all(axis=1)] = 1 # Inside the surface mesh

    # Identify points that could be problematic:
    tol = 1e-15
    mask_tocheck = (distances <= element_diameter + tol).any(axis=1) # Points that are very close to the surface mesh
    mask_tocheck[classification == -1] = True # Points on which the neighbors disagreed
    print("Problematic points:", mask_tocheck.sum())

    # Check problematic points: (This part can still be memory heavy with very big examples)

    if mask_tocheck.sum() > 0:
        GB_estimate, GB_limit = 3.5*(mask_tocheck.sum())*m*(10**-8), 20  # Subdivide the list by memory size.
        subdiv = 1 + int(GB_estimate/GB_limit)
        print("Calculating signed_distances...")      
        
        q = trimesh.proximity.ProximityQuery(mesh) 
        sub_point_mask_tocheck = np.array_split(points[mask_tocheck, :], subdiv)
        signed_distances = q.signed_distance(sub_point_mask_tocheck[0])
        for j in range(len(sub_point_mask_tocheck)-1): # Subsection subdiv>1
            sub_j_signed_distances = q.signed_distance(sub_point_mask_tocheck[j+1])
            signed_distances  = np.concatenate((signed_distances,sub_j_signed_distances))        
        
        # https://trimesh.org/trimesh.proximity.html  #trimesh.proximity.ProximityQuery.signed_distance
        print("Signed_distances calculated")
        # 0: outside, 1: inside, -1: signed_distance = 0
        classification[mask_tocheck] = numba_classify(signed_distances)
    
    # Verify there are no problems and return:
    assert (classification != -1).all(), "Some classification values are still -1"
    return classification.astype(bool)


def hexahedric_mesh(bounding_box, resolution, resolution_equal_d_vox):
    """
    Function creates all the voxels for the bounding_box.

    Parameters
    -----------
    bounding_box: np.ndarray
        Bounding box to enclose the surface mesh.
        The shape is 3 x 2.
    resolution: np.ndarray
        The length of the used to divide the bounding box in the 3 directions.
        The shape is 3 x 1.
    resolution_equal_d_vox: boolean
        The side lengths of the voxels are equivalent to the resolution of the bounding box, 
        otherwise, a new side lengths of the voxels is calculated.       

    Returns
    --------
    list_centroids_hexahedrons: np.ndarray
        A list with the information of the centroids of all voxels in the bounding box.
        The shape is N x 1, with N the number of all voxels in the bounding box.
    list_volume_hexahedrons: np.ndarray
        A list with the information of the volume of all voxels in the bounding box.
        The shape is N x 1, with N the number of all voxels in the bounding box.
    number_of_voxels: np.ndarray
        A list  with the information of the number of voxels along the 3 directions 
        in the bounding box. The shape is 3 x 1.
    resolution_of_voxels: np.ndarray
        A list  with the information of the resolution of all voxels.
        The shape is 3 x 1.
    """

    #Creation of a bounding box from the exterior surface.
    
    d_x, d_y, d_z = resolution
    [[xmin, xmax], [ymin, ymax], [zmin, zmax]] = bounding_box
    n_vox_x, n_vox_y, n_vox_z = [
        int((xmax - xmin) / d_x),
        int((ymax - ymin) / d_y),
        int((zmax - zmin) / d_z),
    ] 
    if resolution_equal_d_vox == True:
        if int((xmax - xmin) / d_x) != (xmax - xmin) / d_x:
            n_vox_x += 1
        if int((ymax - ymin) / d_y) != (ymax - ymin) / d_y:
            n_vox_y += 1
        if int((zmax - zmin) / d_z) != (zmax - zmin) / d_z:
            n_vox_z += 1
        diff_x, diff_y, diff_z = [n_vox_x*d_x-(xmax - xmin),
                                  n_vox_y*d_y-(ymax - ymin),
                                  n_vox_z*d_z-(zmax - zmin)]
        [[xmin, xmax], [ymin, ymax], [zmin, zmax]] = [[xmin-diff_x/2, xmax+diff_x/2], 
                                                      [ymin-diff_y/2, ymax+diff_y/2], 
                                                      [zmin-diff_z/2, zmax+diff_z/2]]
        dx_vox, dy_vox, dz_vox = d_x, d_y, d_z        
    else:        
        if n_vox_x % 2 == 0:
            n_vox_x += 1
        if n_vox_y % 2 == 0:
            n_vox_y += 1
        if n_vox_z % 2 == 0:
            n_vox_z += 1
        dx_vox = (xmax - xmin)/(n_vox_x)
        dy_vox = (ymax - ymin)/(n_vox_y)
        dz_vox = (zmax - zmin)/(n_vox_z)

    number_of_voxels = [n_vox_x, n_vox_y, n_vox_z]

    # Map of the centroids of the voxels contained in the bounding box.
    
    x_h = np.linspace(xmin + dx_vox/2, xmax - dx_vox/2, n_vox_x)
    y_h = np.linspace(ymin + dy_vox/2, ymax - dy_vox/2, n_vox_y)
    z_h = np.linspace(zmin + dz_vox/2, zmax - dz_vox/2, n_vox_z)
    r1, r2, r3 = np.meshgrid(x_h, y_h, z_h, indexing="ij")
    list_centroids_hexahedrons = np.stack((r1.ravel(), r2.ravel(), r3.ravel()), axis=1)
    
    # Volume of each voxel and its resolution.
    
    resolution_of_voxels = [dx_vox, dy_vox, dz_vox]
    list_volume_hexahedrons = (
        np.ones(len(list_centroids_hexahedrons)) * (dx_vox * dy_vox * dz_vox)
    )
    print('Bounding box :', [[xmin, xmax], [ymin, ymax], [zmin, zmax]])
    print('Resolution of voxels :', resolution_of_voxels)
    print('Number of voxels for direction :', number_of_voxels)
    print("Total hexahedrons", len(list_centroids_hexahedrons))
    
    return list_centroids_hexahedrons, list_volume_hexahedrons, number_of_voxels, resolution_of_voxels

def hexahedric_surface(mask_hexahedron, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, normal_vector_direction):
    """
    Function creates a grid containing the center of the voxels of the surface mesh.

    Parameters
    -----------
    mask_hexahedron: np.ndarray
        A boolean array with the information of which voxels are evaluated in a specific domain.
        The shape is N x 1, with N the number of all voxels are evaluated in a specific domain.
    list_centroids_hexahedrons: np.ndarray
        A list with the information of the centroids of all voxels in the bounding box.
        The shape is N x 1, with N the number of all voxels in the bounding box.
    number_of_voxels: np.ndarray
        A list  with the information of the number of voxels along the 3 directions 
        in the bounding box. The shape is 3 x 1.
    resolution_of_voxels: np.ndarray
        A list  with the information of the resolution of all voxels.
        The shape is 3 x 1.
    normal_vector_direction: string
        Direction of the normal vector for creating the surface mesh.
        The options are inside or outside. 

    Returns
    --------

    surf_grid: np.ndarray
        A grid containing the center of the voxels of the surface mesh.
        The shape is N X 1, with N the number of voxels in the surface mesh.
    normals: np.ndarray
        An array containing the direction of the normal vector in the center of the voxels of the
        surface mesh.
        The shape is N X 1, with N the number of voxels in the surface mesh.
    surf_weights: np.ndarray
        An array containing the area of each voxel in the surface mesh. 
        The shape is N X 1, with N the number of voxels in the surface mesh.
    """

    dx_vox, dy_vox, dz_vox = resolution_of_voxels
    n_vox_x, n_vox_y, n_vox_z = number_of_voxels
    if normal_vector_direction=='inside':
        sign = -1
    elif normal_vector_direction=='outside':   
        sign = 1
        
    int_array = np.ones(len(list_centroids_hexahedrons))
    int_array[mask_hexahedron] = 0
    int_array = np.reshape(int_array ,(n_vox_x, n_vox_y, n_vox_z), order="C")
    
    int_array_x = np.zeros((n_vox_x, n_vox_y, n_vox_z))
    int_array_y = np.zeros((n_vox_x, n_vox_y, n_vox_z))
    int_array_z = np.zeros((n_vox_x, n_vox_y, n_vox_z))
    
    for i in range(n_vox_x - 1):
        int_array_x[i, :, :] = int_array[i+1, :, :] - int_array[i, :, :]
    for i in range(n_vox_y - 1):    
        int_array_y[:, i, :] = int_array[:, i+1, :] - int_array[:, i, :]
    for i in range(n_vox_z - 1):    
        int_array_z[:, :, i] = int_array[:, :, i+1] - int_array[:, :, i]
     
    int_array_x = np.reshape(int_array_x, len(list_centroids_hexahedrons))
    int_array_y = np.reshape(int_array_y, len(list_centroids_hexahedrons)) 
    int_array_z = np.reshape(int_array_z, len(list_centroids_hexahedrons))
    
    surf_grid = []
    normals = []
    surf_weights = []
    for i in range(len(list_centroids_hexahedrons)):
        if int_array_x[i] != 0:
            surf_grid.append([list_centroids_hexahedrons[i, 0] + dx_vox/2, list_centroids_hexahedrons[i, 1], list_centroids_hexahedrons[i, 2]])
            nor_vec = np.array([sign, 0, 0]) * int_array_x[i]
            surf_weights.append(dy_vox*dz_vox)
            normals.append(nor_vec)
        if int_array_y[i] != 0:
            surf_grid.append([list_centroids_hexahedrons[i, 0], list_centroids_hexahedrons[i, 1] + dy_vox/2, list_centroids_hexahedrons[i, 2]])
            nor_vec = np.array([0, sign, 0]) * int_array_y[i]
            surf_weights.append(dx_vox*dz_vox)
            normals.append(nor_vec)
        if int_array_z[i] != 0:
            surf_grid.append([list_centroids_hexahedrons[i, 0], list_centroids_hexahedrons[i, 1], list_centroids_hexahedrons[i, 2] + dz_vox/2])
            nor_vec = np.array([0, 0, sign]) * int_array_z[i]
            surf_weights.append(dx_vox*dy_vox)
            normals.append(nor_vec)

    surf_grid = np.array(surf_grid)
    normals = np.array(normals)
    surf_weights = np.array(surf_weights)
    
    return surf_grid, normals, surf_weights

def mask_hexahedron_in_intermediate_domain(mask_hexahedron_ext, mask_hexahedron_int):
    """
    Function creates a boolean array with the information of which voxels are 
    evaluated in the intermediate domain.

    Parameters
    -----------
    mask_hexahedron_ext: np.ndarray
        A boolean array with the information of which voxels are evaluated in a exterior domain.
        The shape is N x 1, with N the number of all voxels are evaluated in a exterior domain. 

    mask_hexahedron_int: np.ndarray
        A boolean array with the information of which voxels are evaluated in a interior domain.
        The shape is N x 1, with N the number of all voxels are evaluated in a interior domain.

    Returns
    --------
    mask_hexahedron_med: np.ndarray
        A boolean array with the information of which voxels are evaluated in a intermediate domain.
        The shape is N x 1, with N the number of all voxels are evaluated in a intermediate domain.
    """
    mask_hexahedron_med = list()
    for i in range(len(mask_hexahedron_ext)):
        if mask_hexahedron_ext[i] == mask_hexahedron_int[i]:
            value = True
        else:
            value = False
        mask_hexahedron_med.append(value)
    return np.array(mask_hexahedron_med)

def one_sphere(radius, bounding_box, resolution, problem, resolution_equal_d_vox):
    """
    Function creates the grid of a concentric sphere 
    centered in (0,0,0) and the grid of the surface for the sphere.

    Parameters
    -----------
    radius: float
        The length of the radius of the sphere.
    bounding_box: np.ndarray
        Bounding box to enclose the surface for the sphere.
        The shape is 3 x 2.
    resolution: np.ndarray
        The length of the used to divide the bounding box in the 3 directions.
        The shape is 3 x 1.
    problem: Problem
        The problem object that contains the information of the problem.
    resolution_equal_d_vox: boolean
        The side lengths of the voxels are equivalent to the resolution of the bounding box, 
        otherwise, a new side lengths of the voxels is calculated.       

    Returns
    --------
    ext_domain: np.ndarray
        A boolean array with the information of which voxels are in the exterior of sphere.
        The shape is N x 1, with N the number of voxels in the exterior of sphere.
    int_domain: np.ndarray
        A boolean array with the information of which voxels are in the interior of sphere.
        The shape is N x 1, with N the number of voxels in the interior of sphere.   
    surface: np.ndarray
        A grid containing the center of the voxels of the surface of the sphere.
        The shape is N X 1, with N the number of voxels in the surface of the sphere.
    """
    
    list_centroids_hexahedrons, volume_weights, number_of_voxels, resolution_of_voxels = hexahedric_mesh(bounding_box, resolution, resolution_equal_d_vox)
    distance_to_center = list_centroids_hexahedrons[:, 0]**2 + list_centroids_hexahedrons[:, 1]**2 + list_centroids_hexahedrons[:, 2]**2
    mask_hexahedron_ext = distance_to_center > radius**2
    mask_hexahedron_int = distance_to_center <= radius**2
    surf_grid, normals, surf_weights = hexahedric_surface(mask_hexahedron_int, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')
    
    ext_domain = Subdomain(problem, name="Exterior domain")
    ext_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_ext], volume_weights[mask_hexahedron_ext], resolution_of_voxels)
    
    int_domain = Subdomain(problem, name="Inner domain")
    int_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_int], volume_weights[mask_hexahedron_int], resolution_of_voxels)
    
    surface = SurfDomain(problem, name="Surface")
    surface.set_geometry(surf_grid, surf_weights, normals, resolution_of_voxels, int_domain, ext_domain)
    
    problem.mesh = list_centroids_hexahedrons
    problem.masks.append(ext_domain)
    problem.masks.append(int_domain)

    print('Hexahedron Ext:', len(ext_domain.mesh))
    print('Hexahedron Int:', len(int_domain.mesh))
    print('Surface Hexahedron Grid:', len(surface.mesh))

    return ext_domain, int_domain, surface

def two_spheres_concentric(radius_int, radius_ext, bounding_box, resolution, problem, resolution_equal_d_vox):
    """
    Function creates the grid of a two concentric sphere 
    centered in (0,0,0) and the grids of the surface for the two sphere.

    Parameters
    -----------
    radius_int: float
        The length of the radius of the interior sphere.
    radius_ext: float
        The length of the radius of the exterior sphere.
    bounding_box: np.ndarray
        Bounding box to enclose the surface for the exterior sphere.
        The shape is 3 x 2.
    resolution: np.ndarray
        The length of the used to divide the bounding box in the 3 directions.
        The shape is 3 x 1.
    problem: Problem
        The problem object that contains the information of the problem.
    resolution_equal_d_vox: boolean
        The side lengths of the voxels are equivalent to the resolution of the bounding box, 
        otherwise, a new side lengths of the voxels is calculated.       

    Returns
    --------
    ext_domain: np.ndarray
        A boolean array with the information of which voxels are in the exterior 
        of exterior sphere. The shape is N x 1, with N the number of voxels in the 
        exterior of exterior sphere.
    med_domain: np.ndarray
        A boolean array with the information of which voxels are between the two spheres.
        The shape is N x 1, with N the number of voxels are between the two spheres.   
    int_domain: np.ndarray
        A boolean array with the information of which voxels are in the interior 
        of interior sphere. The shape is N x 1, with N the number of voxels in the 
        interior of interior sphere.  
    int_surface: np.ndarray
        A grid containing the center of the voxels of the surface of the interior sphere.
        The shape is N X 1, with N the number of voxels in the surface of the interior sphere.
    ext_surface: np.ndarray
        A grid containing the center of the voxels of the surface of the exterior sphere.
        The shape is N X 1, with N the number of voxels in the surface of the exterior sphere.
    """

    list_centroids_hexahedrons, volume_weights, number_of_voxels, resolution_of_voxels = hexahedric_mesh(bounding_box, resolution, resolution_equal_d_vox)
    distance_to_center = list_centroids_hexahedrons[:, 0]**2 + list_centroids_hexahedrons[:, 1]**2 + list_centroids_hexahedrons[:, 2]**2
    mask_hexahedron_ext = distance_to_center > radius_ext**2
    mask_hexahedron_int = distance_to_center <= radius_int**2
    mask_hexahedron_med = mask_hexahedron_in_intermediate_domain(mask_hexahedron_ext, mask_hexahedron_int)
    mask_hexahedron = mask_hexahedron_int + mask_hexahedron_med
    
    int_surf_grid, int_normals, int_surf_weights = hexahedric_surface(mask_hexahedron_int, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')
    ext_surf_grid, ext_normals, ext_surf_weights = hexahedric_surface(mask_hexahedron, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')
    
    ext_domain = Subdomain(problem, name="Exterior domain")
    ext_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_ext], volume_weights[mask_hexahedron_ext], resolution_of_voxels)
    
    med_domain = Subdomain(problem, name="Medium domain")
    med_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_med], volume_weights[mask_hexahedron_med], resolution_of_voxels)
    
    int_domain = Subdomain(problem, name="Inner domain")
    int_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_int], volume_weights[mask_hexahedron_int], resolution_of_voxels)
    
    int_surface = SurfDomain(problem, name="Inner Surface")
    int_surface.set_geometry(int_surf_grid, int_surf_weights, int_normals, resolution_of_voxels, int_domain, med_domain)
    
    ext_surface = SurfDomain(problem, name="Exterior Surface")
    ext_surface.set_geometry(ext_surf_grid, ext_surf_weights, ext_normals, resolution_of_voxels, med_domain, ext_domain)
    
    problem.mesh = list_centroids_hexahedrons
    problem.masks.append(ext_domain)
    problem.masks.append(med_domain)
    problem.masks.append(int_domain)
    
    print('Hexahedron Ext:', len(ext_domain.mesh))
    print('Hexahedron Med:', len(med_domain.mesh))
    print('Hexahedron Int:', len(int_domain.mesh))
    print('Surface Hexahedron Grid Ext:', len(ext_surface.mesh))
    print('Surface Hexahedron Grid Int:', len(int_surface.mesh))

    return ext_domain, med_domain, int_domain, int_surface, ext_surface

def molecule_of_one_surface(grid, bounding_box, resolution, problem, resolution_equal_d_vox):
    """
    Function creates the grid of a molecule and the grid 
    of the surface for the molecule.

    Parameters
    -----------
    grid: string (grid.off)
        Reference surface mesh of the molecule. 
    bounding_box: np.ndarray
        Bounding box to enclose the surface for the molecule.
        The shape is 3 x 2.
    resolution: np.ndarray
        The length of the used to divide the bounding box in the 3 directions.
        The shape is 3 x 1.
    problem: Problem
        The problem object that contains the information of the problem.
    resolution_equal_d_vox: boolean
        The side lengths of the voxels are equivalent to the resolution of the bounding box, 
        otherwise, a new side lengths of the voxels is calculated.       

    Returns
    --------
    ext_domain: np.ndarray
        A boolean array with the information of which voxels are in the exterior of molecule.
        The shape is N x 1, with N the number of voxels in the exterior of molecule.
    int_domain: np.ndarray
        A boolean array with the information of which voxels are in the interior of molecule.
        The shape is N x 1, with N the number of voxels in the interior of molecule.   
    surface: np.ndarray
        A grid containing the center of the voxels of the surface of the molecule.
        The shape is N X 1, with N the number of voxels in the surface of the molecule.
    """
    
    mesh = trimesh.load(grid, process=False)
    if bounding_box == None:
        [[xmin, ymin, zmin], [xmax, ymax, zmax]] = mesh.bounds
        bounding_box = [[xmin, xmax], [ymin, ymax], [zmin, zmax]] 
    
    list_centroids_hexahedrons, volume_weights, number_of_voxels, resolution_of_voxels = hexahedric_mesh(bounding_box, resolution, resolution_equal_d_vox)
    element_diameter = np.max(mesh.edges_unique_length)
    mask_hexahedron_int = contains_kdtree(mesh, list_centroids_hexahedrons, element_diameter, k=4)
    mask_hexahedron_ext = np.logical_not(mask_hexahedron_int)
    surf_grid, normals, surf_weights = hexahedric_surface(mask_hexahedron_int, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')
    
    ext_domain = Subdomain(problem, name="Exterior domain")
    ext_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_ext], volume_weights[mask_hexahedron_ext], resolution_of_voxels)
    
    int_domain = Subdomain(problem, name="Inner domain")
    int_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_int], volume_weights[mask_hexahedron_int], resolution_of_voxels)
    
    surface = SurfDomain(problem, name="Surface")
    surface.set_geometry(surf_grid, surf_weights, normals, resolution_of_voxels, int_domain, ext_domain)
    
    problem.mesh = list_centroids_hexahedrons
    problem.masks.append(ext_domain)
    problem.masks.append(int_domain)

    print('Hexahedron Ext:', len(ext_domain.mesh))
    print('Hexahedron Int:', len(int_domain.mesh))
    print('Surface Hexahedron Grid:', len(surface.mesh))

    return ext_domain, int_domain, surface

def molecule_of_two_surface(grid_exterior, grid_interior, bounding_box, resolution, problem, resolution_equal_d_vox): 
    """
    Function creates the grid of a molecule and the grid 
    of the two surfaces for the molecule.

    Parameters
    -----------
    grid_exterior: string (grid_exterior.off)
        Reference exterior surface mesh of the molecule. 
    grid_interior: string (grid_interior.off)
        Reference interior surface mesh of the molecule. 
    bounding_box: np.ndarray
        Bounding box to enclose the surface for the molecule.
        The shape is 3 x 2.
    resolution: np.ndarray
        The length of the used to divide the bounding box in the 3 directions.
        The shape is 3 x 1.
    problem: Problem
        The problem object that contains the information of the problem.
    resolution_equal_d_vox: boolean
        The side lengths of the voxels are equivalent to the resolution of the bounding box, 
        otherwise, a new side lengths of the voxels is calculated.       

    Returns
    --------
    ext_domain: np.ndarray
        A boolean array with the information of which voxels are in the exterior 
        of exterior surface mesh of the molecule. The shape is N x 1, 
        with N the number of voxels in the exterior of exterior surface mesh of the molecule.
    med_domain: np.ndarray
        A boolean array with the information of which voxels are between the two surface mesh 
        of the molecule. The shape is N x 1, with N the number of voxels are between the two 
        surface mesh of the molecule.  
    int_domain: np.ndarray
        A boolean array with the information of which voxels are in the interior 
        of interior surface mesh of the molecule. The shape is N x 1, with N the number of 
        voxels in the interior of interior surface mesh of the molecule. 
    int_surface: np.ndarray
        A grid containing the center of the voxels interior surface mesh of the molecule.
        The shape is N X 1, with N the number of voxels in interior surface mesh of the molecule.
    ext_surface: np.ndarray
        A grid containing the center of the voxels of the exterior surface mesh of the molecule.
        The shape is N X 1, with N the number of voxels in the exterior surface mesh of the molecule.
    """
    
    mesh_ext = trimesh.load(grid_exterior, process=False)  
    mesh_int = trimesh.load(grid_interior, process=False)
    if bounding_box == None:
        [[xmin, ymin, zmin], [xmax, ymax, zmax]] = mesh_ext.bounds
        bounding_box = [[xmin, xmax], [ymin, ymax], [zmin, zmax]] 

    list_centroids_hexahedrons, volume_weights, number_of_voxels, resolution_of_voxels = hexahedric_mesh(bounding_box, resolution, resolution_equal_d_vox)
    element_diameter_ext = np.max(mesh_ext.edges_unique_length)
    mask_hexahedron_ext = np.logical_not(contains_kdtree(mesh_ext, list_centroids_hexahedrons, element_diameter_ext, k=4))
    element_diameter_int = np.max(mesh_int.edges_unique_length)
    mask_hexahedron_int = contains_kdtree(mesh_int, list_centroids_hexahedrons, element_diameter_int, k=4)    
    mask_hexahedron_med = mask_hexahedron_in_intermediate_domain(mask_hexahedron_ext, mask_hexahedron_int)
    mask_hexahedron = mask_hexahedron_int + mask_hexahedron_med
    
    int_surf_grid, int_normals, int_surf_weights = hexahedric_surface(mask_hexahedron_int, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')
    ext_surf_grid, ext_normals, ext_surf_weights = hexahedric_surface(mask_hexahedron, list_centroids_hexahedrons, number_of_voxels, resolution_of_voxels, 'outside')

    ext_domain = Subdomain(problem, name="Exterior domain")
    ext_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_ext], volume_weights[mask_hexahedron_ext], resolution_of_voxels)
    
    med_domain = Subdomain(problem, name="Medium domain")
    med_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_med], volume_weights[mask_hexahedron_med], resolution_of_voxels)
  
    int_domain = Subdomain(problem, name="Inner domain")
    int_domain.set_geometry(list_centroids_hexahedrons[mask_hexahedron_int], volume_weights[mask_hexahedron_int], resolution_of_voxels)

    int_surface = SurfDomain(problem, name="Inner Surface")
    int_surface.set_geometry(int_surf_grid, int_surf_weights, int_normals, resolution_of_voxels, int_domain, med_domain)

    ext_surface = SurfDomain(problem, name="Exterior Surface")
    ext_surface.set_geometry(ext_surf_grid, ext_surf_weights, ext_normals, resolution_of_voxels, med_domain, ext_domain)

    problem.mesh = list_centroids_hexahedrons
    problem.masks.append(ext_domain)
    problem.masks.append(med_domain)
    problem.masks.append(int_domain)
    
    print('Hexahedron Ext:', len(ext_domain.mesh))
    print('Hexahedron Med:', len(med_domain.mesh))
    print('Hexahedron Int:', len(int_domain.mesh))
    print('Surface Hexahedron Grid Ext:', len(ext_surface.mesh))
    print('Surface Hexahedron Grid Int:', len(int_surface.mesh))

    return ext_domain, med_domain, int_domain, int_surface, ext_surface  
