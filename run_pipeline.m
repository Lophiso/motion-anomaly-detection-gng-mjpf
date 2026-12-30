function run_pipeline(mode)
%RUN_PIPELINE Entry point for reproducing figures or running the full pipeline.
%
% Usage:
%   run_pipeline()           % Default ('figures'): regenerate all 16 PNG
%                            % figures and summary tables from saved results/
%   run_pipeline('figures')  % Same as default; writes to generated/figures/
%   run_pipeline('full')     % Re-run UMKF -> GNG -> MJPF -> Figures from
%                            % raw trajectories in data/; writes to generated/full/
%
% Note on stochasticity:
%   'figures' reproduces the published thresholds and plots from the
%   preserved .mat files in results/. Running 'full' re-executes UMKF noise
%   injection and GNG random weight initialization, which may introduce
%   numerical variation across runs.

if nargin < 1 || isempty(mode)
    mode = 'figures';
end

mode = lower(strtrim(char(mode)));
if ~isrow(mode) || ~ismember(mode, {'figures', 'full'})
    error('Expected mode ''figures'' or ''full''.');
end

originalFolder = pwd;
folderCleanup = onCleanup(@() cd(originalFolder)); %#ok<NASGU>
cd(fileparts(mfilename('fullpath')));
p = projectPaths(mode);

fprintf('============================================================\n');
fprintf('Motion Anomaly Detection (UMKF + GNG + MJPF) — Mode: %s\n', upper(mode));
fprintf('============================================================\n');

if strcmp(mode, 'full')
    fprintf('\nSaving new results to:\n  %s\n', p.outputRoot);

    %% Stage 1: Null Force Filter / UMKF (all 4 split/entity combinations)
    fprintf('\n[Stage 1/4] Running Null Force Filter (UMKF)...\n');
    umkfScript = fullfile(p.umkfDir, 'UMKF.m');
    combos = [
        true,  false;  % Follower training
        false, false;  % Follower testing
        true,  true;   % Attractor training
        false, true    % Attractor testing
    ];
    for k = 1:size(combos, 1)
        cfg = struct('training', combos(k, 1), 'attractor', combos(k, 2));
        runStage(umkfScript, p, cfg);
    end

    %% Stage 2: GNG Clustering and GDBN Vocabulary (Follower N=25, Attractor N=35)
    fprintf('\n[Stage 2/4] Training GNG clusters and building GDBN vocabularies...\n');
    gngClusterScript = fullfile(p.gngDir, 'Algo1Clustering.m');
    gngVocabScript   = fullfile(p.gngDir, 'Algo2Vocabulary.m');
    for isFollower = [true, false]
        cfg = struct('follower', isFollower);
        runStage(gngClusterScript, p, cfg);
        runStage(gngVocabScript, p, cfg);
    end

    %% Stage 3: Markov Jump Particle Filter (Training baseline + Trajectory 10)
    fprintf('\n[Stage 3/4] Running MJPF inference and computing normal baseline...\n');
    mjpfScript = fullfile(p.mjpfDir, 'Alg0_main.m');

    % All 60 normal follower training trajectories (for 3-sigma thresholds)
    runStage(mjpfScript, p, struct( ...
        'dataTrainingBool', false, ...
        'attractor', false, ...
        'trajectoryNum', 10, ...
        'buildTrainingThresholdData', true));

    % Representative normal training trajectory 10
    runStage(mjpfScript, p, struct( ...
        'dataTrainingBool', true, ...
        'attractor', false, ...
        'trajectoryNum', 10, ...
        'buildTrainingThresholdData', false));

    % Representative testing trajectory 10
    runStage(mjpfScript, p, struct( ...
        'dataTrainingBool', false, ...
        'attractor', false, ...
        'trajectoryNum', 10, ...
        'buildTrainingThresholdData', false));
end

%% Stage 4: Generate All Final Figures (01-16) and Print Summary Thresholds
fprintf('\n[Figures] Generating figures 01-16 and summary tables...\n');
figCfg = struct('showFigures', false);
runStage(fullfile(p.visDir, 'ReportFigures.m'), p, figCfg);
runStage(fullfile(p.mjpfDir, 'Plot_MJPF_Training_Abnormalities.m'), p, figCfg);

fprintf('\nDone. All 16 PNG figures are available in:\n  %s\n', p.figOut);

end


function runStage(scriptPath, stagePaths, pipelineCfg)
%RUNSTAGE Execute a script with its own workspace and temporary MATLAB path.
pipelineCfg.paths = stagePaths;
originalPath = path;
originalFigures = findall(groot, 'Type', 'figure');
figureColor = get(groot, 'DefaultFigureColor');
stageCleanup = onCleanup(@() restoreStage(originalPath, originalFigures, figureColor)); %#ok<NASGU>
run(scriptPath);
end


function restoreStage(originalPath, originalFigures, figureColor)
path(originalPath);
set(groot, 'DefaultFigureColor', figureColor);
figures = findall(groot, 'Type', 'figure');
for k = 1:numel(figures)
    if isempty(originalFigures) || ~any(figures(k) == originalFigures)
        delete(figures(k));
    end
end
end
