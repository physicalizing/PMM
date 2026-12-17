"""LAFAN1-resolved clip lists of ControlOperators (Gou & Holden, SIGGRAPH Asia 2025), the data our controller trains on.

  from pmm import datasets
  datasets.files('all')            # 39 clip names: the motion database (whole files, + mirrored copies)
  datasets.ranges('locomotion')    # 12 (clip, start, stop) frame ranges at 60 fps: trajectory / velocity control

Reproduced from github.com/gouruiyu/ControlOperators train.py `tags_data`, commit a14a57c, minus its
five 'style1' / 'style2' rows (marked "to delete; for debug" there). How that repo uses them:
  all         generate_database() loads each listed file whole (ranges ignored, duplicates dropped) and appends a
              mirrored copy -> 39 files, 542,547 frames (151 min) x 2; the 'uncontrolled' mode trains on every frame.
  locomotion  the only ranges used for the 'trajectory' and 'velocity_facing' controls (control_encoder.py):
              11 files, 12 ranges, 156,215 frames (43 min) x 2.
  dance       defined but read by no training code.
Quirks kept as-is: run2_subject4 has two 'all' rows (the file is used once) and its locomotion ranges skip frames
[8609, 11162); range ends are exclusive frame indices at 60 fps. There is no held-out split (7 subject-5 clips train).
Not used at all (38 clips): every fallAndGetUp, ground, multipleActions, obstacles, push, pushAndFall, pushAndStumble.
Mirroring there goes through world positions + IK, so mirrored clips carry Geno's mirrored (left/right asymmetric) bone
offsets; our fixed-offset ragdoll needs its own mirror (geno.py).
"""

SOURCE = 'github.com/gouruiyu/ControlOperators@a14a57c2fbbc1845d4b450214e02f9e5001fc32f train.py tags_data'
FPS = 60  # Hz, frame indices below

TAGS = (
    ('aiming1_subject1', 'all', 0, 14367),
    ('aiming1_subject4', 'all', 0, 14367),
    ('aiming2_subject2', 'all', 0, 18343),
    ('aiming2_subject3', 'all', 0, 18343),
    ('aiming2_subject5', 'all', 0, 18343),
    ('dance1_subject1', 'all', 0, 7889),
    ('dance1_subject2', 'all', 0, 7889),
    ('dance1_subject3', 'all', 0, 7889),
    ('dance2_subject1', 'all', 0, 13541),
    ('dance2_subject2', 'all', 0, 13541),
    ('dance2_subject3', 'all', 0, 13541),
    ('dance2_subject4', 'all', 0, 13541),
    ('dance2_subject5', 'all', 0, 13541),
    ('fight1_subject2', 'all', 0, 14693),
    ('fight1_subject3', 'all', 0, 14693),
    ('fight1_subject5', 'all', 0, 14693),
    ('fightAndSports1_subject1', 'all', 0, 14709),
    ('fightAndSports1_subject4', 'all', 0, 14709),
    ('jumps1_subject1', 'all', 0, 9835),
    ('jumps1_subject2', 'all', 0, 9835),
    ('jumps1_subject5', 'all', 0, 9835),
    ('run1_subject2', 'all', 0, 14269),
    ('run1_subject5', 'all', 0, 14269),
    ('run2_subject1', 'all', 0, 14689),
    ('run2_subject4', 'all', 0, 8609),
    ('run2_subject4', 'all', 0, 14688),
    ('sprint1_subject2', 'all', 0, 16387),
    ('sprint1_subject4', 'all', 0, 16387),
    ('walk1_subject1', 'all', 0, 15679),
    ('walk1_subject2', 'all', 0, 15679),
    ('walk1_subject5', 'all', 0, 15679),
    ('walk2_subject1', 'all', 0, 14291),
    ('walk2_subject3', 'all', 0, 14291),
    ('walk2_subject4', 'all', 0, 14291),
    ('walk3_subject1', 'all', 0, 14795),
    ('walk3_subject2', 'all', 0, 14795),
    ('walk3_subject3', 'all', 0, 14795),
    ('walk3_subject4', 'all', 0, 14795),
    ('walk3_subject5', 'all', 0, 14795),
    ('walk4_subject1', 'all', 0, 9835),
    ('run1_subject2', 'locomotion', 0, 14269),
    ('run1_subject5', 'locomotion', 0, 14269),
    ('run2_subject1', 'locomotion', 0, 14689),
    ('run2_subject4', 'locomotion', 0, 8609),
    ('run2_subject4', 'locomotion', 11162, 14688),
    ('sprint1_subject2', 'locomotion', 0, 16387),
    ('sprint1_subject4', 'locomotion', 0, 16387),
    ('walk1_subject1', 'locomotion', 0, 15679),
    ('walk1_subject2', 'locomotion', 0, 15679),
    ('walk1_subject5', 'locomotion', 0, 15679),
    ('walk3_subject2', 'locomotion', 0, 14795),
    ('walk3_subject4', 'locomotion', 0, 6247),
    ('dance1_subject1', 'dance', 0, 7889),
    ('dance1_subject2', 'dance', 0, 7889),
    ('dance1_subject3', 'dance', 0, 7889),
    ('dance2_subject1', 'dance', 0, 13541),
    ('dance2_subject2', 'dance', 0, 13541),
    ('dance2_subject3', 'dance', 0, 13541),
    ('dance2_subject4', 'dance', 0, 13541),
    ('dance2_subject5', 'dance', 0, 13541),
)


def files(tag):
    """tag -> clip names in first-listed order, duplicates dropped (how ControlOperators builds its database)"""
    return list(dict.fromkeys(name for name, t, _, _ in TAGS if t == tag))


def ranges(tag):
    """tag -> [(clip, start, stop)] frame ranges at FPS, stop exclusive"""
    return [(name, a, b) for name, t, a, b in TAGS if t == tag]
