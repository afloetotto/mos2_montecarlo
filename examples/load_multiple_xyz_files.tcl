# Loads multiple xyz files and treats the first one as a trajectory with many frames
# Usage: vmd -e load_multiple_xyz_files.tcl -args trajectory.xyz file1.xyz file2.xyz ...
# First argument has to be the trajectory
#
# Get the trajectory file (first argument)
set traj_file [lindex $argv 0]

# Get the rest of the files (static molecules)
set other_files [lrange $argv 1 end]

# Load other (static) molecules first
foreach file $other_files {
    mol new $file type xyz waitfor all
}

# Load the trajectory last
mol new $traj_file type xyz waitfor all
set traj_mol [molinfo top]  ;# Now trajectory is the top mol

# Apply CPK representation to all molecules
foreach mol [molinfo list] {
    mol top $mol
    mol delrep 0 $mol
    mol representation CPK 1.0 0.3 12.0 12.0
    mol addrep $mol
}

# (Optional) Print confirmation
puts "Trajectory molecule loaded last as molecule ID: $traj_mol"

