"""Background car that follows a route at constant speed (E6 hidden-intention layouts).

A plain kinematic ``Vehicle`` (as in every earlier layout) drives straight along its initial heading.
``RouteVehicle`` steers along its planned route (lane-following steering borrowed from
highway-env's ``ControlledVehicle``) with zero acceleration, so it can turn but never brakes.
It deliberately is *not* a ``ControlledVehicle``: ``RegulatedRoad`` applies its priority / yielding
rules only between ``ControlledVehicle`` instances, and background cars must not yield.
"""
from __future__ import annotations

from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle


class RouteVehicle(Vehicle):
    TAU_ACC = ControlledVehicle.TAU_ACC
    TAU_HEADING = ControlledVehicle.TAU_HEADING
    TAU_LATERAL = ControlledVehicle.TAU_LATERAL
    TAU_PURSUIT = ControlledVehicle.TAU_PURSUIT
    KP_A = ControlledVehicle.KP_A
    KP_HEADING = ControlledVehicle.KP_HEADING
    KP_LATERAL = ControlledVehicle.KP_LATERAL
    MAX_STEERING_ANGLE = ControlledVehicle.MAX_STEERING_ANGLE

    def __init__(self, road, position, heading: float = 0, speed: float = 0):
        super().__init__(road, position, heading, speed)
        self.target_lane_index = self.lane_index
        self.target_speed = speed
        self.route = None

    plan_route_to = ControlledVehicle.plan_route_to
    follow_road = ControlledVehicle.follow_road
    steering_control = ControlledVehicle.steering_control

    def act(self, action=None) -> None:
        self.follow_road()
        super().act({"steering": self.steering_control(self.target_lane_index), "acceleration": 0.0})
