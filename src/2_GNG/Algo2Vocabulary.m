%% Properties of clusters (Vocabulary)

if ~exist('pipelineCfg','var')
    clc
    clear all
    close all
end

if exist('pipelineCfg','var') && isfield(pipelineCfg,'paths')
    p = pipelineCfg.paths;
else
    addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))), '-begin');
    p = projectPaths();
end

addpath(p.gngDir);

if exist('pipelineCfg','var') && isfield(pipelineCfg,'follower')
    follower = pipelineCfg.follower;
else
    follower = false;
end


%% Load clustered data

if follower == true

    load(fullfile(p.gngOut,'VocabularyGNGF.mat'),'net')

else

    load(fullfile(p.gngOut,'VocabularyGNGA.mat'),'net')

end

DataLength        = size(net.data,1) ;

% Assignment of each sample to a cluster
nodesInTime       = net.Discrete_data;

% Samples assigned to each cluster
datanodes         = net.datanodes ;

% Number of clusters
N                 = net.N;

trajectorySize    = net.UMKF.TrajectorySize;

TotalTrajectories = net.UMKF.num_trajectories;


%% Compute vocabulary properties

% Cluster means
[nodesMean,nodesMean_Pos ,nodesMean_Vel ] = GetMean(datanodes);

% Cluster covariances
[nodesCov ,nodesCov_Pos ,nodesCov_Vel ] = GetCovariance(datanodes);

% Cluster acceptance radii
[nodesRadAccept, nodesRadAccept_Pos,nodesRadAccept_Vel ]  = GetRadius(datanodes);

% Transition matrix
[transitionMat, DiscreteTrajectories] = GetTransitionMatrix(N,nodesInTime, ...
    trajectorySize,TotalTrajectories);

% Temporal transition matrices
timeMats = GetTemporalTimeMat(N,nodesInTime);

% Maximum residence time in each cluster
net = CalculateMaxClustersTime (net);


%% Store vocabulary properties

% Means
net.nodesMean = nodesMean;

net.nodesMean_Pos = nodesMean_Pos;

net.nodesMean_Vel = nodesMean_Vel;

% Covariances
net.nodesCov = nodesCov;

net.nodesCov_Pos = nodesCov_Pos;

net.nodesCov_Vel = nodesCov_Vel;

% Acceptance radii
net.nodesRadAccept = nodesRadAccept;

net.nodesRadAccept_Pos = nodesRadAccept_Pos;

net.nodesRadAccept_Vel = nodesRadAccept_Vel;

% Transition matrix
net.transitionMat = transitionMat;

% Temporal transition matrices
net.transMatsTime = timeMats;

net.DiscreteTrajectories = DiscreteTrajectories;

if follower == true

    save(fullfile(p.gngOut,'VocabularyGNGF.mat'),'net')

else

    save(fullfile(p.gngOut,'VocabularyGNGA.mat'),'net')

end


%% Plot vocabulary

mycolors = colorcube;

radius = nodesRadAccept;

% Clusters containing training samples
validNodes = ~cellfun(@isempty,datanodes);

h = figure;

hold on

scatter(net.data(:,1),net.data(:,2),60, ...
        mycolors(nodesInTime,:),'.','LineWidth',1)

scatter(nodesMean(validNodes,1), ...
        nodesMean(validNodes,2), ...
        250,'+','k','linewidth',2)

quiver(nodesMean(validNodes,1), ...
       nodesMean(validNodes,2), ...
       nodesMean(validNodes,3), ...
       nodesMean(validNodes,4), ...
       'LineWidth',1.8,'Color','r', ...
       'AutoScale','on','AutoScaleFactor',0.4)

a = (1:N)';

b = num2str(a);

c = cellstr(b);

text(net.w(validNodes,1), ...
     net.w(validNodes,2), ...
     c(validNodes), ...
     'linewidth',4)

xlim([-45 0])

ylim([-15 25])

title('Attractor GNG Vocabulary')

xlabel('x')

ylabel('y')

grid on


%% Plot transition matrix

figure

imagesc(transitionMat)

colorbar

caxis([0 1])

xlabel('Next state')

ylabel('Current state')

xticks(1:N)

yticks(1:N)

if follower == true

    title('Follower GNG Transition Matrix')

else

    title('Attractor GNG Transition Matrix')

end

axis square
