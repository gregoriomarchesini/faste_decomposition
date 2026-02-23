import networkx as nx
import numpy as np

class Task:
    __counter = 0
    def __init__(self, timespan: list[int, int], 
                       edges: list[int, int], 
                       rel_position: list[float, float] | list[float, float, float], 
                       size: float, 
                       period_num:int,
                       operator: str = "always"):
        self.timespan     = timespan
        self.edges        = edges
        self.rel_position = rel_position
        self.size         = size
        self.period_num   = period_num
        self.operator     = operator
        self.ID           = Task.__counter
        Task.__counter   += 1



