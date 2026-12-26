# Import IntersectionEnv for easy access
from .intersection_class import IntersectionEnv, MultiAgentIntersectionEnv, ContinuousIntersectionEnv

# Optionally, include other modules or functions in the package
# For example, if there are utility functions:
# from .utilities import some_utility_function

# Same results, less time (MAPS_FAST_SIM=0 keeps highway_env's own functions).
from src import fastsim

fastsim.install()
