%% Fourth Algorithm: Abnormality detection

if ~exist('pipelineCfg','var')
    close all
    clear
    clc
end

%% Set parameters

% True for training data, false for testing data
dataTrainingBool  = false;

% True for attractor data, false for follower data
attractor         = false;

% Selected trajectory
trajectoryNum     = 10;

% Number of particles
N = 20;


%% Training threshold reference

% true: process all normal training trajectories
% false: run MJPF on the selected trajectory
buildTrainingThresholdData = false;

if exist('pipelineCfg','var')
    if isfield(pipelineCfg,'dataTrainingBool')
        dataTrainingBool = pipelineCfg.dataTrainingBool;
    end
    if isfield(pipelineCfg,'attractor')
        attractor = pipelineCfg.attractor;
    end
    if isfield(pipelineCfg,'trajectoryNum')
        trajectoryNum = pipelineCfg.trajectoryNum;
    end
    if isfield(pipelineCfg,'buildTrainingThresholdData')
        buildTrainingThresholdData = pipelineCfg.buildTrainingThresholdData;
    end
end

% Reproducible particle-filter runs
rng(1);


%% Project paths

if exist('pipelineCfg','var') && isfield(pipelineCfg,'paths')
    p = pipelineCfg.paths;
else
    addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))), '-begin');
    p = projectPaths();
end

% Ensure MJPF_functions/kf_update is active and not shadowed by ekfukf
pathEntries = strsplit(path, pathsep);
if any(strcmp(pathEntries, p.ekfukfDir))
    rmpath(p.ekfukfDir);
end
addpath(p.mjpfDir, '-begin');
addpath(p.mjpfFuncDir, '-begin');

% Create output folder if needed
if ~exist(p.mjpfOut,'dir')
    mkdir(p.mjpfOut);
end

set(0,'defaultfigurecolor',[1 1 1])


%% Select learned GNG vocabulary

if attractor == true
    load(fullfile(p.gngOut,'VocabularyGNGA.mat'),'net');
else
    load(fullfile(p.gngOut,'VocabularyGNGF.mat'),'net');
end


%% Build normal-training anomaly reference

% Process each normal trajectory independently and combine
% the resulting anomaly measurements.
if buildTrainingThresholdData == true

    %% Load normal training data

    if attractor == true

        load(fullfile(p.umkfOut,'dataAttractor.mat'),'data');
        entityName = 'attractor';

    else

        load(fullfile(p.umkfOut,'dataFollower.mat'),'data');
        entityName = 'follower';

    end


    % Normal training trajectories
    trainingDataCell = data.MMCell;

    % Combined normal training samples
    trainingDataAll = cell2mat(trainingDataCell');

    % Number of training trajectories
    numTrajectories = numel(trainingDataCell);


    %% Initialize anomaly results

    trainAll.mean_error = [];
    trainAll.CLA        = [];
    trainAll.CLB        = [];
    trainAll.KLDA       = [];

    % Store results for each trajectory
    trainAll.perTrajectory = cell(1,numTrajectories);

    % Run information
    trainAll.numTrajectories = numTrajectories;
    trainAll.entity = entityName;
    trainAll.Nparticles = N;


    %% Run MJPF for each normal trajectory

    for tr = 1:numTrajectories

        fprintf('Processing normal training trajectory %d of %d\n', ...
                tr,numTrajectories);

        currentTrajectory = trainingDataCell{tr};

        % Disable MJPF plotting during the batch run
        estimationTrain = MJPF( ...
            currentTrajectory', ...
            trainingDataAll', ...
            net, ...
            N, ...
            false);

        trainAll.perTrajectory{tr} = estimationTrain;


        %% Combine anomaly measurements

        % Exclude the MJPF initialization sample
        trainAll.mean_error = ...
            [trainAll.mean_error, ...
             estimationTrain.mean_error(2:end)];

        trainAll.CLA = ...
            [trainAll.CLA, ...
             estimationTrain.CLA(2:end)];

        trainAll.CLB = ...
            [trainAll.CLB, ...
             estimationTrain.CLB(2:end)];

        trainAll.KLDA = ...
            [trainAll.KLDA, ...
             estimationTrain.sommaKLD_simmetrica(2:end)];

    end


    %% Save normal-training anomaly reference

    fileName = ['abn_train_all_' entityName '.mat'];

    save(fullfile(p.mjpfOut,fileName),'trainAll');


    fprintf('\n');
    fprintf('Finished processing all normal training trajectories.\n');
    fprintf('Saved training anomaly reference as:\n');
    fprintf('%s\n',fullfile(p.mjpfOut,fileName));

    % End batch calculation
    return

end


%% Select training or testing data

if dataTrainingBool == true

    if attractor == true

        load(fullfile(p.umkfOut,'dataAttractor.mat'),'data');

        testingData  = data.MMCell{1,1};
        trainingData = data.MMCell;

    else

        load(fullfile(p.umkfOut,'dataFollower.mat'),'data');

        testingData  = data.MMCell{trajectoryNum};
        trainingData = data.MMCell;

    end

else

    if attractor == true

        % Testing trajectory
        load(fullfile(p.umkfOut,'dataAttractorTest.mat'),'data');

        testingData = data.MMCell{1,1};

        % Normal training data
        load(fullfile(p.umkfOut,'dataAttractor.mat'),'data');

        trainingData = data.MMCell;

    else

        % Testing trajectory
        load(fullfile(p.umkfOut,'dataFollowerTest.mat'),'data');

        testingData = data.MMCell{trajectoryNum};

        % Normal training data
        load(fullfile(p.umkfOut,'dataFollower.mat'),'data');

        trainingData = data.MMCell;

    end

end


%% MJPF application

trainingData = cell2mat(trainingData');

figure

[estimationAbn] = MJPF( ...
    testingData', ...
    trainingData', ...
    net, ...
    N);


%% Mean and covariance

% Mean cluster positions
averageState = net.nodesMean_Pos;

% Mean cluster velocities
averageDiv = net.nodesMean_Vel;

% Position acceptance radii
radiusState = net.nodesRadAccept_Pos;

% Velocity acceptance radii
radiusDiv = net.nodesRadAccept_Vel;


%% Plot observation, prediction and update

t = figure;

t.Position = [544 100 987 898];

hax = axes;


% Cluster labels
a = [1:net.N]';
b = num2str(a);
c = cellstr(b);

text(hax, ...
     averageState(:,1)+0.5, ...
     averageState(:,2)+0.5, ...
     c, ...
     'linewidth',4);

hold on


% Mean cluster velocities
quiver(hax, ...
       averageState(:,1), ...
       averageState(:,2), ...
       averageDiv(:,1), ...
       averageDiv(:,2), ...
       'b', ...
       'AutoScale','off');


% Mean cluster positions
scatter(hax, ...
        averageState(:,1), ...
        averageState(:,2), ...
        'ob');


% Cluster acceptance regions
for a = 1:net.N

    x = averageState(a,1) - radiusState(a);
    y = averageState(a,2) - radiusState(a);

    posPage = [x y ...
               2*radiusState(a) ...
               2*radiusState(a)];

    r = rectangle(hax, ...
                  'Position',posPage, ...
                  'Curvature',[1 1], ...
                  'LineStyle',':');

end


title('Figure 2: observation vs. prediction vs. update')


for i = 1:size(testingData,1)

    % Observed velocity
    q = quiver(hax, ...
               testingData(i,1), ...
               testingData(i,2), ...
               testingData(i,3), ...
               testingData(i,4), ...
               'r', ...
               'Autoscale','off');

    q.MaxHeadSize = 5;


    % Prediction
    quiver(hax, ...
           estimationAbn.TrajPred(1,i,end), ...
           estimationAbn.TrajPred(2,i,end), ...
           estimationAbn.TrajPred(3,i,end), ...
           estimationAbn.TrajPred(4,i,end), ...
           'k', ...
           'AutoScale','off');

    scatter(hax, ...
            estimationAbn.TrajPred(1,i,end), ...
            estimationAbn.TrajPred(2,i,end), ...
            '+k');


    % Update
    quiver(hax, ...
           estimationAbn.TrajUpdate(1,i,end), ...
           estimationAbn.TrajUpdate(2,i,end), ...
           estimationAbn.TrajUpdate(3,i,end), ...
           estimationAbn.TrajUpdate(4,i,end), ...
           'g', ...
           'AutoScale','off');

    scatter(hax, ...
            estimationAbn.TrajUpdate(1,i,end), ...
            estimationAbn.TrajUpdate(2,i,end), ...
            '+g');

    box on
    grid on

    pause(0.1)

end


%% Save results

if attractor == true
    entityName = 'attractor';
else
    entityName = 'follower';
end


if dataTrainingBool == true
    dataType = 'train';
else
    dataType = 'test';
end


fileName = ['abn_' ...
            dataType '_' ...
            entityName ...
            '_traj' ...
            num2str(trajectoryNum) ...
            '.mat'];


save(fullfile(p.mjpfOut,fileName),'estimationAbn');
