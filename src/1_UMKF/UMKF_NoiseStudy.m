%% UMKF Noise Sensitivity Study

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

% Ensure custom kf_update in third_party/ekfukf is not shadowed
pathEntries = strsplit(path, pathsep);
if any(strcmp(pathEntries, p.mjpfFuncDir))
    rmpath(p.mjpfFuncDir);
end
addpath(p.ekfukfDir, '-begin');


%% Noise sensitivity experiment

% Evaluate the effect of different process and measurement noise values
% on a representative normal training trajectory.


%% Select training trajectory

trajectoryNum = 10;


%% Load follower training data

load(fullfile(p.umkfOut,'dataFollower.mat'),'data');

% Measurements for the selected trajectory
Y = data.datacell{trajectoryNum}';


%% UMKF model

A = [1 0 0 0;
     0 1 0 0;
     0 0 0 0;
     0 0 0 0];

H = [1 0 0 0;
     0 1 0 0];


%% Study 1: Process noise

% Measurement noise is fixed at r1 = 0.1.
sigValues = [0.05 0.2 0.5];

r1 = 0.1;
R = diag([r1 r1]);

meanInnovation_Q = zeros(size(sigValues));

figure

for s = 1:length(sigValues)

    sig_a = sigValues(s);
    Q = eye(4)*sig_a^2;

    innovations = zeros(size(Y,2),2);

    for j = 1:size(Y,2)

        if j == 1
            m = [Y(1,1) Y(2,1) 0 0]';
            P = diag([0.1 0.1 0.1 0.1]);
        end

        [m,P] = kf_predict(m,P,A,Q);

        [m,P,~,inn] = kf_update(m,P,Y(:,j),H,R);

        innovations(j,:) = inn';

    end

    % Mean magnitude of x-y innovation
    meanInnovation_Q(s) = ...
        mean(mean(abs(innovations),2));

    subplot(length(sigValues),1,s)

    plot(innovations(:,1),'r')
    hold on
    plot(innovations(:,2),'b')

    title(['Process noise: \sigma_a = ' num2str(sig_a)])

    ylabel('Innovation')
    legend('x innovation','y innovation')
    grid on

end

xlabel('Time instant')


%% Study 2: Measurement noise

% Process noise is fixed at sig_a = 0.2.
rValues = [0.01 0.1 1];

sig_a = 0.2;
Q = eye(4)*sig_a^2;

meanInnovation_R = zeros(size(rValues));

figure

for r = 1:length(rValues)

    r1 = rValues(r);
    R = diag([r1 r1]);

    innovations = zeros(size(Y,2),2);

    for j = 1:size(Y,2)

        if j == 1
            m = [Y(1,1) Y(2,1) 0 0]';
            P = diag([0.1 0.1 0.1 0.1]);
        end

        [m,P] = kf_predict(m,P,A,Q);

        [m,P,~,inn] = kf_update(m,P,Y(:,j),H,R);

        innovations(j,:) = inn';

    end

    % Mean magnitude of x-y innovation
    meanInnovation_R(r) = ...
        mean(mean(abs(innovations),2));

    subplot(length(rValues),1,r)

    plot(innovations(:,1),'r')
    hold on
    plot(innovations(:,2),'b')

    title(['Measurement noise: r_1 = ' num2str(r1)])

    ylabel('Innovation')
    legend('x innovation','y innovation')
    grid on

end

xlabel('Time instant')


%% Numerical results

ProcessNoiseResults = table( ...
    sigValues', ...
    meanInnovation_Q', ...
    'VariableNames', ...
    {'SigmaA','MeanAbsoluteInnovation'});

MeasurementNoiseResults = table( ...
    rValues', ...
    meanInnovation_R', ...
    'VariableNames', ...
    {'MeasurementVariance','MeanAbsoluteInnovation'});

disp(' ')
disp('PROCESS NOISE STUDY')
disp(ProcessNoiseResults)

disp(' ')
disp('MEASUREMENT NOISE STUDY')
disp(MeasurementNoiseResults)
