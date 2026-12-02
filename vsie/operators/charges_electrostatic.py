"""
Module has functions to calculate electrical charges.
"""

import numpy as _np

def _electrical_charges(epsilon, kappa, dom, position, charge):
    """
    Electrical charges for the volume integral formulation.

    Parameters
    -----------
    epsilon: float
        Epsilon evaluated in a specific domain. 
    kappa: float
        Kappa evaluated in a specific domain.
    dom: np.ndarray
        Centers of the voxels of the domain in order.
        The shape is N x 3, with N the number of voxels.
    position: np.ndarray 
        Points where the charges are located.
        The shape is N x 3, with N the number of charges.
    charge: np.ndarray 
        Value of the electrical charges located in the solute.
        The shape is N x 1, with N the number of charges.    

    Returns
    -------
    q_r: np.ndarray
        Value of the volume integral of the electric chargesevery voxel.
        The shape is N x 1, with N the number of voxels.
    """
    q_r = 0
    for i in range(len(charge)):
        r = _np.linalg.norm(dom - position[i], axis=1)
        exp_kr = _np.exp(-kappa*r)
        q_r = charge[i] * exp_kr / (4*_np.pi* r*epsilon) + q_r
    return q_r 

def electrical_charges(subdomain, epsilon, kappa, position, charge):
    """
    Electrical charges of the solute for the formulation of the volume integral.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain of the problem.
    epsilon: float
        Epsilon evaluated in a specific domain. 
    kappa: float
        Kappa evaluated in a specific domain.
    position: np.ndarray 
        Points where the charges are located.
        The shape is N x 3, with N the number of charges.
    charge: np.ndarray 
        Value of the electrical charges located in the solute.
        The shape is N x 1, with N the number of charges.       
       
    Returns
    -------
    q_r: np.ndarray
        Value of the volume integral of the electric chargesevery voxel.
        The shape is N x 1, with N the number of voxels.
    """
    dom = subdomain.mesh
     
    return _electrical_charges(epsilon, kappa, dom, position, charge)

def correction_of_charges_position(subdomain, position, tolerance):
    """
    Corrects the position of the charges in case the distance between the charges and the position of the voxels is less than a specific tolerance.

    Parameters
    -----------
    subdomain: Subdomain
        Subdomain of the problem.
    position: np.ndarray 
        Points where the charges are located.
        The shape is N x 3, with N the number of charges. 
    tolerance: float
        Tolerance to define the minimum distance between the position of a charge and the position of the nearest voxel.
        
    Returns
    -------
    new_position: np.ndarray 
        New points where the charges are located.
        The shape is N x 3, with N the number of charges.
    """
    dom = subdomain.mesh
    new_position = position
    value_boolean = False
    
    for i in range(len(new_position)):
        r = _np.linalg.norm(dom - new_position[i], axis=1)
        if _np.any(r<tolerance) == True:
            print("Charges position correction number {0}".format(i))
            new_position[i] = new_position[i] + [tolerance,0,0]
            value_boolean = True
            
    if value_boolean == True:
        print("Modified position")
    else:
        print("Unmodified position")  
    return new_position

"""
Based on the Github repository at [https://github.com/MichalBosy/FEM_BEM_coupling/blob/8c29421d51c2c1f83f06a35878186af188f9e5e3/Poisson-Boltzmann/readpqr.py]
"""
def readpqr(filename):
    """
    Read charge information from pqr file
    Arguments
    ----------
    filename: name of the file that contains the surface information.
               (filename.pqr)
    REAL    : data type.
    Returns
    -------
    pos     : (Nqx3) array, positions of the charges.
    q       : (Nqx1) array, value of the charges.
    r       : (Nqx1) array, value of the radius.
    """
    REAL =_np.float64
    with open(filename, 'r') as f:
        lines = f.readlines()

    pos = []
    q = []
    r = []
    for line in lines:
        line = line.split()

        if line[0] == 'ATOM':
            x, y, z, q0 = [REAL(i) for i in line[5:-1]]
            r0 = REAL(line[-1])
            q.append(q0)
            r.append(r0)
            pos.append([x, y, z])

    pos = _np.array(pos)
    q = _np.array(q)
    r = _np.array(r)
    
    return pos, q, r
