## Get the text environment discription of each hard task

def get_text(env):
    if env == 'Carrier-v1':
        return 'In this task, the robot is required to carry a package from the left side of the environment and place it on a vertically raised table located at the far right. ' \
               'The environment consists of a package and a stepped ground, where the robot must descend from a higher platform onto a lower level before approaching the table. The table is represented as a tall vertical extension of the ground, serving as the final placement area for the package. ' \
               'To successfully complete the task, the robot must maintain stability while traversing the uneven ground and accurately position the package on top of the table.'
    elif env == 'BeamSlider-v0':
        return (
            "In this task, the robot must push a single long horizontal beam from left to right by interacting "
            "with it from underneath. "
            "The beam is a movable object, while the elevated pegs are fixed supports. "
            "At the beginning, the beam rests on the first few pegs and cannot be pushed from above; "
            "the robot must operate below the beam and below the peg level. "

            "The environment consists of a flat ground, a sequence of fixed elevated pegs, and the movable beam "
            "supported by these pegs. "
            "The key interaction regions are the horizontal gaps between neighboring pegs. "
            "The robot needs to pass through the space below the pegs, enter these gaps, and use them as operating "
            "windows to contact the underside of the beam. "

            "To complete the task, the robot must coordinate upward and forward forces: it should lift or support "
            "the beam from below while also pushing it forward so that the beam slides across the pegs. "
            "The main difficulty is not simply the number of pegs, but the limited operating space between pegs "
            "and the need to apply effective upward-forward forces through these gaps. "

            "A simplified version should preserve the same beam-pushing mechanism, the left-to-right motion "
            "direction, and the under-beam interaction structure."
        )
        # return 'In this task, the robot is required to push and slide a horizontal beam across a series of elevated pegs from underneath.' \
        #        'The environment consists of a flat ground, several fixed pegs placed above the ground, and a beam that initially rests on the first few pegs. The pegs are separated by large and clear horizontal gaps, and there is sufficient vertical clearance between the ground and the pegs so that the robot can pass underneath them without being blocked.' \
        #        'To successfully complete the task, the robot must first move through the open space below the pegs, then reach the gap between two neighboring pegs, and finally apply coordinated upward and forward forces to push the beam forward.'
    elif env == 'Lifter-v0':
        return 'In this task, the robot is challenged to retrieve a square box positioned at the bottom of a concave depression (hole) in the ground.' \
               'Unlike locomotion or horizontal pushing tasks, the environment imposes a vertical constraint where the box is initially situated below the robot base level.' \
               'To succeed, the robot must evolve a morphology capable of reaching downwards into the depression, establishing a stable grip or support underneath the object, and generating sufficient vertical lift to hoist the box out of the hole and onto the flat terrain.'
    elif env == 'Climber-v2':
        return 'In this task, the robot is required to climb upward inside a narrow vertical pipe by pressing against the surrounding walls. ' \
               'The environment consists of a tall, pipe-shaped structure with two parallel vertical walls forming a confined climbing channel. ' \
               'The robot starts at the bottom of the pipe and must generate sufficient lateral and upward forces to ascend along the walls while preventing itself from slipping or falling.'
    elif env == 'ObstacleTraverser-v1':
        return 'In this task, the robot is required to walk across a highly uneven terrain composed of irregularly spaced bumps and steps of varying heights. ' \
               'The environment features a bumpy ground surface with frequent elevation changes, creating numerous small obstacles that challenge the robot’s stability, adaptability, and coordination. ' \
               'To successfully traverse the terrain, the robot must maintain balance while continuously adjusting its posture and contact points to adapt to the unpredictable surface geometry.'
    elif env == 'Hurdler-v0':
        return 'In this task, the robot is required to walk forward across a series of tall vertical obstacles distributed along a flat ground. ' \
               'The environment consists of a continuous flat floor with multiple evenly spaced upright barriers of varying heights. ' \
               'To successfully complete the task, the robot must coordinate its motion to step over or vault past each hurdle without losing balance or becoming stuck.'
    elif env == 'PlatformJumper-v0':
        return 'In this task, the robot is required to traverse seven floating platforms that are positioned at different heights and separated by small gaps. ' \
               'The environment consists of a series of narrow, discontinuous platforms suspended above empty space, forming a nonlinear path with varying elevation levels. ' \
               'To successfully complete the task, the robot must jump or step across the gaps while maintaining balance and stability on each landing.'
    elif env == 'GapJumper-v0':
        return 'In this task, the robot is required to traverse five floating platforms that are evenly spaced but separated by relatively large gaps. ' \
               'All platforms are positioned at the same height, forming a discontinuous pathway suspended above empty space. ' \
               'To successfully complete the task, the robot must generate sufficient forward momentum to jump across the wide gaps while maintaining balance and stability upon landing.'
    else:
        return None