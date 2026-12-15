"""Read-only lift RPC; deliberately does not instantiate x2robot.Robot."""
import json
import sys
import time
from .lift import validate_height


def read_position(lift):
    return validate_height(lift.get_lift_position(timeout=.5).position)


def main():
    from x2robot.channel_manager import RobotChannelManager
    from x2robot.sdk import LiftControllerStub
    channels=RobotChannelManager(sys.argv[1])
    try:
        lift=LiftControllerStub(channels.get_channel('sensor'))
        print(json.dumps(dict(position_m=read_position(lift),read_at_ns=time.time_ns())))
    finally:
        for channel in channels.channels.values():channel.close()


if __name__=='__main__':main()
