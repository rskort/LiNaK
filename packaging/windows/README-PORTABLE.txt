LiNaK Studio for Windows

Extract the entire ZIP archive before launching LiNaK.exe. Keep the _internal
folder next to the executable. Python does not need to be installed.

Open LiNaK trajectories and computed HDF5 results with Open Files, drag them into the window,
or drop files onto LiNaK.exe. Each result opens in its own tab. Launching the
app again activates the running instance.

Create a Windows shortcut to LiNaK.exe if you want an icon on your desktop.
No installer or file associations are required.

Settings and recent-file paths are stored for your Windows user account.
Plot profiles remain inside the result HDF5 files. Save Profile saves them;
exporting a figure or data also saves the current profile.
File > Rename File (F2) edits the base name while preserving the complete
file-type ending, such as .density.h5, .position.h5, or .traj.h5.
Trajectory tabs provide read-only metadata and an all-atom 3D preview. Display
wrapping never changes the trajectory or its caches. No additional viewer is required.
Computations continue to be available through the separately installed LiNaK CLI.

LiNaK is distributed under Apache-2.0. See LICENSE and _internal/licenses
for the included dependency notices.
