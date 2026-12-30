%% Project paths

if ~exist('pipelineCfg','var')
    clc
    clear
    close all
end

if exist('pipelineCfg','var') && isfield(pipelineCfg,'paths')
    p = pipelineCfg.paths;
else
    addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))), '-begin');
    p = projectPaths();
end

% Ensure custom 8-output kf_update in third_party/ekfukf is not shadowed
pathEntries = strsplit(path, pathsep);
if any(strcmp(pathEntries, p.mjpfFuncDir))
    rmpath(p.mjpfFuncDir);
end
addpath(p.ekfukfDir, '-begin');

% Create UMKF output folder if needed
if ~exist(p.umkfOut,'dir')
    mkdir(p.umkfOut);
end

%% Select training/testing and attractor/follower data

if exist('pipelineCfg','var') && isfield(pipelineCfg,'training')
    training  = pipelineCfg.training;
    attractor = pipelineCfg.attractor;
else
    training  = true; % true for training data, false for testing data
    attractor = true; % true for attractor data, false for follower data
end

if training == true
    load(fullfile(p.rawData,'Training_Data.mat'))
else
    load(fullfile(p.rawData,'Testing_Data.mat'))
end

%% Extract data

% Select follower or attractor measurements
if attractor == false
    PosNoiseX = PosNoiseX1;
    PosNoiseY = PosNoiseY1;
else
    out_PosX = TrajectAttrX1;
    out_PosY =  TrajectAttrY1;
    TrajectAttrX1 = awgn(out_PosX,10);
    TrajectAttrY1 = awgn(out_PosY,10);
    PosNoiseX = TrajectAttrX1;
    PosNoiseY = TrajectAttrY1;
end

[max_number_points, num_trajectories] = size(PosNoiseX);

%% Prepare trajectories

% Remove zero padding and store trajectories of different lengths in cells
dataC = [];
TrajectorySize =[];
datacell = cell(1,num_trajectories);

for j = 1:num_trajectories

    currentTrajectory = [PosNoiseX(:,j) PosNoiseY(:,j)]'; % Current trajectory
    currentTrajectorySave = currentTrajectory;
    currentTrajectory(currentTrajectory==0) = []; % Remove zero padding

    sizeTrajectory = size(currentTrajectory,2); % Trajectory size after removing zeros

    if sum(sum(currentTrajectorySave==0)) > 0
        currentTrajectory = reshape(currentTrajectory,2,size(currentTrajectory,2)/2);
    end

    dataC = [dataC; currentTrajectory']; % Combine all trajectories
    TrajectorySize = [TrajectorySize; size(currentTrajectory,2)]; % Store trajectory length
    datacell{j} = currentTrajectory'; % Store individual trajectory

end

%% Plot trajectories

figure;
scatter(dataC(:,1),dataC(:,2),'b');
hold on
grid on
box on
title('Training set trajectories');
xlabel('x');
ylabel('y');
hold off


%% UMKF (Null Force Filter)

% State transition matrix
A = [1  0  0  0;
    0  1  0  0;
    0  0  0  0;
    0  0  0  0];

% Process noise
sig_a = 0.2;
Q = eye(4) * sig_a^2;

% Measurement model
H = [1 0 0 0;
    0 1 0 0];

% Measurement noise
r1 = 1e-1;
R = diag([r1 r1]);

% State dimension: position x, position y, velocity x, velocity y
state_dim = 4;

% Initialize result matrices
MM = zeros(size(dataC,1), state_dim);
Abnormalinn = zeros(size(dataC,1), 1);
stateNoise = zeros(size(dataC,1), state_dim);
index = 1;
Traj = zeros(size(dataC,1), state_dim);

for i = 1:num_trajectories

    % Select one trajectory
    Y = datacell{i}';

    % Filtering
    for j = 1:size(Y,2)

        % Initial state mean and covariance
        if j ==1
            m = [Y(1,1) Y(2,1) 0 0]';
            P = diag([0.1 0.1 0.1 0.1]);
        end

        % Prediction
        [m,P] = kf_predict(m,P,A,Q);

        % Update
        [m,P,K,inn,IM,~,~,Abnormalinn1] = kf_update(m,P,Y(:,j),H,R);

        MM(index,1:2) = m(1:2,1)'; % Estimated x-y position
        Traj(index,1:2) = Y(:,j)'; % Measured x-y position
        MM(index,3:4) = inn'; % Innovation components
        Traj(index,3:4) = inn';
        Abnormalinn(index,1) = Abnormalinn1(1,1)';
        stateNoise(index,:) = gauss_rnd(m(:,1),P(:,:,1))'; % Sample state uncertainty

        index = index + 1;

    end

end

%% Select a random trajectory

a = 1;
b = num_trajectories;
rnd = randi([a b],1,1);

% Separate results by trajectory
state_rndCell = cell(1,num_trajectories);
StartPoint = 0;
AbnormalinnCell = cell(1,num_trajectories);
stateNoiseCell = cell(1,num_trajectories);
TrajCell = cell(1,num_trajectories);

for j = 1:1:num_trajectories

    EndPoint = TrajectorySize(j,1);
    e = EndPoint+StartPoint;

    state_rndCell{j} = MM(StartPoint+1:e,:);
    AbnormalinnCell{j} = Abnormalinn(StartPoint+1:EndPoint+StartPoint,:);
    stateNoiseCell{j} = stateNoise(StartPoint+1:EndPoint+StartPoint,:);
    TrajCell{j}= Traj(StartPoint+1:EndPoint+StartPoint,:);

    StartPoint = e;

end

state_rnd = state_rndCell{rnd};
Abnormalinn =  AbnormalinnCell{rnd};
stateNoise = stateNoiseCell{rnd};


%% Optional attractor trajectory visualization

%{

figure

plot(state_rnd(:,1), state_rnd(:,2), '-o')
hold on

scatter(state_rnd(1,1), state_rnd(1,2), 100, 'filled')
scatter(state_rnd(end,1), state_rnd(end,2), 100, 'filled')

legend('Trajectory','Start','End')
xlabel('x')
ylabel('y')
title('Selected trajectory with start and end points')
grid on
box on
hold off

%}


%% Innovation

figure;

subplot(1,2,1)

scatter(state_rnd(:,1),state_rnd(:,2))
title('Random selected trajectory')
xlabel('x')
ylabel('y')

subplot(1,2,2)

hold on
plot(state_rnd(:,3), 'r');
plot(state_rnd(:,4), 'b');

min_value = min(min(state_rnd(:, 3)), min(state_rnd(:, 4)));
max_value = max(max(state_rnd(:, 3)), max(state_rnd(:, 4)));

axis([0 size(state_rnd, 1), min_value, max_value])

title('Error');
legend('Error on x','Error on y');
xlabel('time instant');
grid on
box on
hold off


%% Store results

data.datacell = datacell;
data.MMCell = state_rndCell;
data.TrajCell = TrajCell;
data.stateNoiseCell = stateNoiseCell;
data.TrajectorySize = TrajectorySize;
data.MM = MM;
data.Trajectory = Traj;
data.TrajectoryNum = rnd;
data.CurrentTrajectory = state_rnd;
data.num_trajectories = num_trajectories;


%% Save results

if training == true && attractor == true
    save(fullfile(p.umkfOut,'dataAttractor.mat'),'data')

elseif training == true && attractor == false
    save(fullfile(p.umkfOut,'dataFollower.mat'),'data')

elseif training == false && attractor == true
    save(fullfile(p.umkfOut,'dataAttractorTest.mat'),'data')

else
    save(fullfile(p.umkfOut,'dataFollowerTest.mat'),'data')
end
