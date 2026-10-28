def get_class_name(env):
    if env == 'eCarrier-v1':
        return 'CarrySmallRectToTableEasy'
    elif env == 'eBeamSlider-v0':
        return 'SlideBeamEasy'
    elif env == 'eLifter-v0':
        return 'LiftSmallRectEasy'
    elif env == 'eObstacleTraverser-v1':
        return 'WalkingBumpyEasy'
    elif env == 'eHurdler-v0':
        return 'VerticalBarrierEasy'
    elif env == 'ePlatformJumper-v0':
        return 'FloatingPlatformEasy'
    elif env == 'eGapJumper-v0':
        return 'GapsEasy'
    else:
        return None