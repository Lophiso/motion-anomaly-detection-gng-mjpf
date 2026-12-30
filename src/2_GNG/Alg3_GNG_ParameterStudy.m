%% GNG Parameter Study

if ~exist('pipelineCfg','var')
    clear
    close all
    clc
end

%% Project paths

if exist('pipelineCfg','var') && isfield(pipelineCfg,'paths')
    p = pipelineCfg.paths;
else
    addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))), '-begin');
    p = projectPaths();
end

%% GNG functions

addpath(p.gngDir);

if ~exist(p.gngOut,'dir')
    mkdir(p.gngOut);
end

%% Select follower or attractor

if exist('pipelineCfg','var') && isfield(pipelineCfg,'follower')
    follower = pipelineCfg.follower;
else
    follower = false;
end

%% Load UMKF training data

if follower
    load(fullfile(p.umkfOut,'dataFollower.mat'),'data');
    entityName = 'follower';
else
    load(fullfile(p.umkfOut,'dataAttractor.mat'),'data');
    entityName = 'attractor';
end

InputData = data.MM;


%% Parameter study

% Evaluate different vocabulary sizes over multiple runs.
% The remaining GNG parameters are kept fixed.
Nvalues = [10 15 20 25 30 35 40];

numRuns = 5;

covResults     = zeros(length(Nvalues),numRuns);
entropyResults = zeros(length(Nvalues),numRuns);


%% Fixed GNG parameters

params.MaxIt = 20;
params.L = 50;
params.epsilon_b = 0.2;
params.epsilon_n = 0.005;
params.alpha = 0.5;
params.delta = 0.995;
params.T = 50;

params.betaWeight  = 1;
params.alphaWeight = 1;


%% Test each number of nodes

for k = 1:length(Nvalues)

    params.N = Nvalues(k);

    for run = 1:numRuns

        fprintf('Testing N = %d, run %d of %d\n', ...
            params.N,run,numRuns);

        % Repeatable random seed for each run
        rng(params.N*100 + run);


        %% Train GNG

        netStudy = GrowingNeuralGasNetwork( ...
            InputData,params,true);


        %% Metric 1: Within-cluster innovation covariance

        covScore = [];

        for n = 1:netStudy.N

            clusterData = netStudy.datanodes{n};

            if size(clusterData,1) > 1

                % Innovation components of the generalized state
                velCov = cov(clusterData(:,3:4));

                covScore(end+1) = trace(velCov);

            end

        end

        covResults(k,run) = mean(covScore);


        %% Metric 2: Normalized transition entropy

        [T,~] = GetTransitionMatrix( ...
            netStudy.N, ...
            netStudy.Discrete_data, ...
            data.TrajectorySize, ...
            data.num_trajectories);

        rowEntropy = [];

        for i = 1:netStudy.N

            probabilities = T(i,:);
            probabilities = probabilities(probabilities > 0);

            if ~isempty(probabilities)

                H = -sum(probabilities .* log(probabilities));

                % Normalize entropy by the number of possible states
                Hnormalized = H/log(netStudy.N);

                rowEntropy(end+1) = Hnormalized;

            end

        end

        entropyResults(k,run) = mean(rowEntropy);

        close all

    end

end


%% Calculate statistics across runs

meanCov = mean(covResults,2);
stdCov  = std(covResults,0,2);

meanEntropy = mean(entropyResults,2);
stdEntropy  = std(entropyResults,0,2);


%% Results table

Results = table( ...
    Nvalues', ...
    meanCov, ...
    stdCov, ...
    meanEntropy, ...
    stdEntropy, ...
    'VariableNames', ...
    {'NumberOfNodes', ...
     'MeanVelocityCovariance', ...
     'StdVelocityCovariance', ...
     'MeanNormalizedEntropy', ...
     'StdNormalizedEntropy'});

disp(Results)


%% Plot covariance

figure

errorbar( ...
    Nvalues, ...
    meanCov, ...
    stdCov, ...
    '-o', ...
    'LineWidth',1.5)

xlabel('Number of GNG nodes')
ylabel('Average velocity covariance')
title([entityName ' - GNG cluster compactness'])

grid on


%% Plot normalized transition entropy

figure

errorbar( ...
    Nvalues, ...
    meanEntropy, ...
    stdEntropy, ...
    '-o', ...
    'LineWidth',1.5)

xlabel('Number of GNG nodes')
ylabel('Normalized transition entropy')
title([entityName ' - GNG transition entropy'])

grid on


%% Save parameter-study results

save(fullfile( ...
    p.gngOut, ...
    ['GNG_parameter_study_' entityName '.mat']), ...
    'Results', ...
    'covResults', ...
    'entropyResults');
