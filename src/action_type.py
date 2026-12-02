'''
Adapted from https://github.com/google-research/google-research/tree/master/android_in_the_wild
'''

import enum

class ActionType(enum.IntEnum):

  UNUSED_0 = 0
  UNUSED_1 = 1
  UNUSED_2 = 2
  UNUSED_8 = 8
  UNUSED_9 = 9


  TYPE = 3

  DUAL_POINT = 4

  PRESS_BACK = 5
  PRESS_HOME = 6

  PRESS_ENTER = 7


  STATUS_TASK_COMPLETE = 10

  STATUS_TASK_IMPOSSIBLE = 11