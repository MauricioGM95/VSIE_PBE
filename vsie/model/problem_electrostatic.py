'''
Module has the definition of the Problem class.
'''

import numpy as _np

class Problem(object):
    """
    Class that defines the problem.
    """

    def __init__(self, epsilon, kappa):
        """
        Constructor of the Problem class.

        Parameters
        ----------
        epsilon: float
            Epsilon of the background medium.
        kappa: float
            Kappa of the background medium.
        """
        
        self.ext_epsilon = epsilon
        self.ext_kappa = kappa

        self.subdomains = []
        self.mesh = None
        self.masks = []

    def set_problem(self):
        """
        Set the problem.
        """
        for subdomain in self.subdomains:
            subdomain.set_up_subdomain()


class Subdomain(object):
    """
    Class that defines a subdomain of the geometry.
    """

    def __init__(self, 
                 problem,
                 name=None, 
                 epsilon=None, 
                 kappa=None, 
                 epsilon_gradient=None):
        """
        Constructor of the Subdomain class.

        Parameters
        ----------
        problem: Problem
            Problem object.
        name: str
            Name of the subdomain.
        epsilon: function
            Epsilon of the subdomain.
        kappa: function
            Kappa of the subdomain.
        epsilon_gradient: function
            Gradient of the epsilon of the subdomain.
        """
        
        self.problem = problem
        self.problem.subdomains.append(self)
        self.name = name
        self.mesh = None
        self.volumes = None
        self.epsilon = epsilon
        self.epsilon_gradient = epsilon_gradient
        self.kappa = kappa
        self.surface = False

    def set_geometry(self, mesh, volumes, resolution):
        """
        Set the geometry of the subdomain.

        Parameters
        ----------
        mesh: ndarray
            Mesh of the subdomain.
        volumes: ndarray
            Value of the volume of the voxels of the subdomain.
        """
        
        self.mesh = mesh
        self.volumes = volumes
        self.resolution = resolution

    def create_physical_functions(self):
        """
        Creates the physical functions of the subdomain.
        It creates the alpha and beta functions for the subdomain.
        """
        ext_epsilon = self.problem.ext_epsilon
        ext_kappa = self.problem.ext_kappa
        
        self.alpha = _np.zeros(self.mesh.shape[0], dtype=_np.float64)
        self.beta = _np.zeros(self.mesh.shape[0], dtype=_np.float64)
        self.alpha_gradient = _np.zeros(self.mesh.shape, dtype=_np.float64)

        # Get the mesh points for the subdomain
        mesh_points = self.mesh

        # Calculate alpha and beta for the subdomain
        alpha = self.epsilon(*mesh_points.T)/ext_epsilon  - 1  
        beta = self.epsilon(*mesh_points.T)*self.kappa(*mesh_points.T)**2 \
                /ext_epsilon - ext_kappa**2
        
        # Store the results in the alpha and beta arrays
        self.alpha[:] = alpha
        self.beta[:] = beta

        if self.epsilon_gradient is not None:
            # Calculate the alpha gradient for the subdomain
            self.alpha_gradient[:, 0] = self.epsilon_gradient[0](*mesh_points.T)  
            self.alpha_gradient[:, 1] = self.epsilon_gradient[1](*mesh_points.T)  
            self.alpha_gradient[:, 2] = self.epsilon_gradient[2](*mesh_points.T)  

            self.alpha_gradient = self.alpha_gradient/ext_epsilon 


    def get_physical_data(self):
        """
        Creates the physical functions of the subdomain from data.
        It creates the alpha and beta functions for the subdomain.
        """

        ext_epsilon = self.problem.ext_epsilon
        ext_kappa = self.problem.ext_kappa
        
        self.alpha = _np.zeros(self.mesh.shape[0], dtype=_np.float64)
        self.beta = _np.zeros(self.mesh.shape[0], dtype=_np.float64)
        self.alpha_gradient = _np.zeros(self.mesh.shape[0], dtype=_np.float64)

        # Calculate alpha and beta for the subdomain
        alpha = self.epsilon/ext_epsilon - 1 
        beta =  self.epsilon * self.kappa**2 \
               / ext_epsilon - ext_kappa**2 
        
        # Store the results in the alpha and beta arrays
        self.alpha[:] = alpha
        self.beta[:] = beta

        if self.epsilon_gradient is not None:
            # Calculate the alpha gradient for the subdomain
            self.alpha_gradient[:, 0] = self.epsilon_gradient[0]/ext_epsilon 
            self.alpha_gradient[:, 1] = self.epsilon_gradient[1]/ext_epsilon 
            self.alpha_gradient[:, 2] = self.epsilon_gradient[2]/ext_epsilon 
 
    def set_up_subdomain(self):
        """
        Set up the subdomain.
        """
        if self.mesh is None:
            raise ValueError("Mesh not set.")
        if callable(self.epsilon):
            self.create_physical_functions()
        else:
            self.get_physical_data()

class SurfDomain(Subdomain):
    """
    Class that defines a surface subdomain of the geometry.
    """

    def __init__(self, problem, name=None, epsilon=None, kappa=None):
        """
        Constructor of the SurfDomain class.

        Parameters
        ----------
        problem: Problem
            Problem object.
        name: str
            Name of the subdomain.
        epsilon: function
            Epsilon of the subdomain.
        kappa: function
            Kappa of the subdomain.
        """
        
        super().__init__(problem, name, epsilon, kappa)
        self.surface = True

    def set_geometry(self, mesh, volumes, normals, resolution, inner_subdomain, outer_subdomain=None,
                     epsilon_at_surface=None):
        """
        Set the geometry of the surface subdomain.

        Parameters
        ----------
        mesh: ndarray
            Mesh of the subdomain.
        volumes: ndarray
            Value of the volume of the voxels of the subdomain.
        normals: ndarray
            Normals of the surface of the subdomain.
        inner_subdomain: Subdomain
            Inner subdomain of the surface subdomain.
        outer_subdomain: Subdomain
            Outer subdomain of the surface subdomain.
        epsilon_at_surface: list
            List of ndarrays containing the epsilon values at the surface of the subdomain.
            It is assumed that the first value is the epsilon of the inner subdomain 
            and the second value is the epsilon of the outer subdomain.
            This is used to calculate the alpha difference at the surface of the subdomain
            using data.
        """
        
        self.mesh = mesh
        self.volumes = volumes
        self.normals = normals
        self.resolution = resolution
        self.inner_subdomain = inner_subdomain
        self.outer_subdomain = outer_subdomain
        self.epsilon_at_surface = epsilon_at_surface


    def create_physical_functions(self):
        """
        Creates the physical functions of the subdomain.
        It creates the jump of the alpha and mu function for the surface.
        """

        # Get alpha difference at the surface
        ext_epsilon = self.problem.ext_epsilon

        num_voxels = self.mesh.shape[0]
        self.diff_alpha = _np.zeros(num_voxels, dtype=_np.float64)
        int_aux = _np.zeros(num_voxels, dtype=_np.float64)
        ext_aux = _np.zeros(num_voxels, dtype=_np.float64)
        int_aux[:] = self.inner_subdomain.epsilon(*self.mesh.T)/ext_epsilon - 1 
        if self.outer_subdomain is not None:
            ext_aux[:] = self.outer_subdomain.epsilon(*self.mesh.T)/ext_epsilon - 1 

        self.diff_alpha[:] = int_aux - ext_aux

        self.alpha_in = lambda x,y,z: self.inner_subdomain.epsilon(x,y,z)/ext_epsilon - 1
        self.alpha_out = lambda x,y,z: self.outer_subdomain.epsilon(x,y,z)/ext_epsilon - 1
        
        self.alpha = _np.zeros(self.mesh.shape[0], dtype=_np.float64)
        self.alpha[:] = 0.5*(self.alpha_in(*self.mesh.T)+self.alpha_out(*self.mesh.T))

        self.mu = _np.zeros(num_voxels, dtype=_np.float64)
        self.mu[:] = self.alpha_out(*self.mesh.T)+1   
        
        self.mu_2 = _np.zeros(num_voxels, dtype=_np.float64)
        self.mu_2[:] = (self.alpha_in(*self.mesh.T)+1)/(self.alpha_out(*self.mesh.T)+1)
        
    def get_physical_data(self):
        """
        Creates the physical functions of the subdomain from data.
        It creates the jump of the alpha and mu function for the surface.
        """
        # Get alpha difference at the surface
        ext_epsilon = self.problem.ext_epsilon
        
        num_voxels = self.mesh.shape[0]
        self.diff_alpha = _np.zeros(num_voxels, dtype=_np.float64)
        int_aux = self.epsilon_at_surface[0]/ext_epsilon - 1
        ext_aux = self.epsilon_at_surface[1]/ext_epsilon - 1
        self.diff_alpha[:] = ext_aux - int_aux  

        outer_alpha = self.epsilon_at_surface[1]/ext_epsilon - 1
        inner_alpha = self.epsilon_at_surface[0]/ext_epsilon - 1

        self.alpha = 0.5*(outer_alpha + inner_alpha)

        self.mu = _np.zeros(num_voxels, dtype=_np.float64)
        self.mu[:] = outer_alpha +1

        self.mu_2 = _np.zeros(num_voxels, dtype=_np.float64)
        self.mu_2[:] = (inner_alpha+1)/(outer_alpha +1)        

    def set_up_subdomain(self):
        """
        Set up the subdomain.
        """
        if self.mesh is None:
            raise ValueError("Mesh not set.")
        if self.epsilon_at_surface is None:
            self.create_physical_functions()
        else:
            self.get_physical_data()

