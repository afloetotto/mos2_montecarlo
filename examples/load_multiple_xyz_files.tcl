# Loads multiple xyz files and treats the first one as a trajectory with many frames
# Usage: vmd -e load_multiple_xyz_files.tcl -args trajectory.xyz file1.xyz file2.xyz ...
#
# First argument is the trajectory
set traj_file [lindex $argv 0]

# Load the trajectory (multi-frame)
mol new $traj_file type xyz waitfor all

# Apply CPK to the trajectory (molecule 0)
mol delrep 0 0
mol representation CPK 1.0 0.3 12.0 12.0
mol addrep 0

# Load remaining files as separate molecules
set i 1
foreach file [lrange $argv 1 end] {
    mol new $file type xyz
    set molid [molinfo top]
    mol delrep 0 $molid
    mol representation CPK 1.0 0.3 12.0 12.0
    mol addrep $molid
}
