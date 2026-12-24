from pathlib import Path
import shlex
import subprocess as sp

here = Path(__file__).resolve().parent
root = here.parents[1]
build = root / 'build'
commands = sp.check_output(['ninja', '-t', 'commands', 'train'], cwd=build, text=True).splitlines()
compile = next(s for s in commands if ' -c ' in s and s.endswith('/src/train.cpp'))
flags = shlex.split(compile.split(' -MD ')[0]) + ['-I' + str(root), '-O1', '-g0']
original = (root / 'src/mcts.cpp').read_text()
barrier = original.replace('1, static_cast<size_t>(g.simulations) / MAX_IN_FLIGHT_WAVES);', '1, 32);')
barrier = barrier.replace('waveSizes.size() >= static_cast<size_t>(MAX_IN_FLIGHT_WAVES)', 'waveSizes.size() >= 1')
assert 'waveSizes.size() >= 1' in barrier and '1, 32);' in barrier
(here / 'mcts-barrier32.cpp').write_text(barrier)
for source, name in [('heldout.cpp', 'v3-heldout'), ('mcts-barrier32.cpp', 'v3-barrier')]:
    sp.run(flags + ['-o', name + '.o', '-c', str(here / source)], cwd=build, check=True)
for tag in ('auto', 'wave32'):
    name = 'v3-heldout-' + tag
    for cmd in commands[-2:]:
        cmd = cmd.replace('CMakeFiles/train.dir/src/train.cpp.o', 'v3-heldout.o')
        cmd = cmd.replace('CMakeFiles/train.dir/cmake_device_link.o', name + '.dlink.o')
        cmd = cmd.replace(' -o train ', ' -o '+name+' ')
        if tag == 'wave32':
            cmd = cmd.replace('CMakeFiles/train.dir/src/mcts.cpp.o', 'v3-barrier.o')
        sp.run(cmd, shell=True, cwd=build, check=True)
