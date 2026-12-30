function p = projectPaths(mode)
%PROJECTPATHS Resolve portable project directory paths relative to repo root.

p.root = fileparts(mfilename('fullpath'));

% Datasets, intermediate results, and figures
p.rawData    = fullfile(p.root, 'data');
p.outputRoot = fullfile(p.root, 'results');
p.gngStudyDir = fullfile(p.outputRoot, 'GNG');
p.figOut     = fullfile(p.root, 'figures');

if nargin > 0
    p.figOut = fullfile(p.root, 'generated', 'figures');
    if strcmp(mode, 'full')
        [~, runName] = fileparts(tempname);
        runDir = fullfile(p.root, 'generated', 'full', runName);
        p.outputRoot = fullfile(runDir, 'results');
        p.figOut = fullfile(runDir, 'figures');
    end
end

p.umkfOut    = fullfile(p.outputRoot, 'UMKF');
p.gngOut     = fullfile(p.outputRoot, 'GNG');
p.mjpfOut    = fullfile(p.outputRoot, 'MJPF');

% Source code and third-party dependency folders
p.umkfDir     = fullfile(p.root, 'src', '1_UMKF');
p.gngDir      = fullfile(p.root, 'src', '2_GNG');
p.mjpfDir     = fullfile(p.root, 'src', '3_MJPF');
p.mjpfFuncDir = fullfile(p.mjpfDir, 'MJPF_functions');
p.visDir      = fullfile(p.root, 'src', 'visualization');
p.ekfukfDir   = fullfile(p.root, 'third_party', 'ekfukf');

end
