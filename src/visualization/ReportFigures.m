%% REPORT FIGURES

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
addpath(p.gngDir);

if ~exist(p.figOut,'dir')
    mkdir(p.figOut);
end

% false = save figures without opening many windows
% true  = show figures while generating them
if exist('pipelineCfg','var') && isfield(pipelineCfg,'showFigures')
    showFigures = pipelineCfg.showFigures;
else
    showFigures = false;
end

if showFigures
    figVisibility = 'on';
else
    figVisibility = 'off';
end

set(0,'defaultfigurecolor',[1 1 1]);


%% 1. DATASET - TRAINING


trainRaw = load(fullfile( ...
    p.rawData,'Training_Data.mat'));

[followerX,followerY] = validXY( ...
    trainRaw.PosNoiseX1,trainRaw.PosNoiseY1);

[attractorX,attractorY] = validXY( ...
    trainRaw.TrajectAttrX1,trainRaw.TrajectAttrY1);

fig = figure('Visible',figVisibility);

scatter(followerX,followerY,8,'b','filled')
hold on
scatter(attractorX,attractorY,8,'r','filled')

xlabel('x')
ylabel('y')
title('Training Dataset')
legend('Follower','Attractor')
grid on
box on

saveReportFigure(fig,p.figOut,'01_Dataset_Training');

if ~showFigures
    close(fig)
end


%% 2. DATASET - TESTING


testRaw = load(fullfile( ...
    p.rawData,'Testing_Data.mat'));

[followerX,followerY] = validXY( ...
    testRaw.PosNoiseX1,testRaw.PosNoiseY1);

[attractorX,attractorY] = validXY( ...
    testRaw.TrajectAttrX1,testRaw.TrajectAttrY1);

fig = figure('Visible',figVisibility);

scatter(followerX,followerY,8,'b','filled')
hold on
scatter(attractorX,attractorY,8,'r','filled')

xlabel('x')
ylabel('y')
title('Testing Dataset')
legend('Follower','Attractor')
grid on
box on

saveReportFigure(fig,p.figOut,'02_Dataset_Testing');

if ~showFigures
    close(fig)
end


%% 3. UMKF - REPRESENTATIVE FOLLOWER TRAJECTORY

UF = load(fullfile(p.umkfOut,'dataFollower.mat'),'data');

trajectoryNum = 10;

stateFollower = UF.data.MMCell{trajectoryNum};

fig = figure('Visible',figVisibility);

subplot(1,2,1)

plot(stateFollower(:,1),stateFollower(:,2),'-o')

xlabel('x')
ylabel('y')
title(['Follower Training Trajectory ' num2str(trajectoryNum)])

grid on
box on


subplot(1,2,2)

plot(stateFollower(:,3),'r')
hold on
plot(stateFollower(:,4),'b')

xlabel('Time instant')
ylabel('Innovation')

title('UMKF Innovation')

legend('Innovation x','Innovation y')

grid on
box on

saveReportFigure(fig,p.figOut,'03_UMKF_Follower_Innovation');

if ~showFigures
    close(fig)
end



%% 4. UMKF NOISE SENSITIVITY

Y = UF.data.datacell{trajectoryNum}';

A = [1 0 0 0;
     0 1 0 0;
     0 0 0 0;
     0 0 0 0];

H = [1 0 0 0;
     0 1 0 0];

%% Process noise study

sigValues = [0.05 0.2 0.5];

R = diag([0.1 0.1]);

meanInnovationQ = zeros(size(sigValues));

for k = 1:length(sigValues)

    Q = eye(4)*sigValues(k)^2;

    innovations = runNFF(Y,A,H,Q,R);

    meanInnovationQ(k) = ...
        mean(mean(abs(innovations),2));

end


%% Measurement noise study

rValues = [0.01 0.1 1];

Q = eye(4)*0.2^2;

meanInnovationR = zeros(size(rValues));

for k = 1:length(rValues)

    R = diag([rValues(k) rValues(k)]);

    innovations = runNFF(Y,A,H,Q,R);

    meanInnovationR(k) = ...
        mean(mean(abs(innovations),2));

end


fig = figure('Visible',figVisibility);

subplot(1,2,1)

plot(sigValues,meanInnovationQ,'-o','LineWidth',1.5)

xlabel('\sigma_a')
ylabel('Mean absolute innovation')
title('Process Noise Sensitivity')

grid on


subplot(1,2,2)

plot(rValues,meanInnovationR,'-o','LineWidth',1.5)

xlabel('Measurement variance r_1')
ylabel('Mean absolute innovation')
title('Measurement Noise Sensitivity')

grid on

saveReportFigure(fig,p.figOut,'04_UMKF_Noise_Sensitivity');

if ~showFigures
    close(fig)
end


%% Print noise results

ProcessNoiseResults = table( ...
    sigValues', ...
    meanInnovationQ', ...
    'VariableNames', ...
    {'SigmaA','MeanAbsoluteInnovation'});

MeasurementNoiseResults = table( ...
    rValues', ...
    meanInnovationR', ...
    'VariableNames', ...
    {'MeasurementVariance','MeanAbsoluteInnovation'});

disp(' ')
disp('FINAL UMKF NOISE STUDY')
disp(ProcessNoiseResults)
disp(MeasurementNoiseResults)


%% 5-8. FINAL FOLLOWER GNG RESULTS


F = load(fullfile(p.gngOut,'VocabularyGNGF.mat'),'net');

%% GNG topology

fig = figure('Visible',figVisibility);

PlotResults(F.net.data,F.net.w,F.net.C);

title(['Follower GNG Topology - ' ...
       num2str(F.net.N) ' States'])

saveReportFigure(fig,p.figOut,'05_GNG_Follower_Topology');

if ~showFigures
    close(fig)
end


%% Follower vocabulary

fig = figure('Visible',figVisibility);

plotVocabulary(F.net,'Follower GNG Vocabulary');

saveReportFigure(fig,p.figOut,'06_GNG_Follower_Vocabulary');

if ~showFigures
    close(fig)
end


%% Follower transition matrix

fig = figure('Visible',figVisibility);

plotTransitionMatrix( ...
    F.net.transitionMat, ...
    'Follower GNG Transition Matrix');

saveReportFigure(fig,p.figOut, ...
    '07_GNG_Follower_TransitionMatrix');

if ~showFigures
    close(fig)
end


%% Follower parameter study

followerStudy = load(fullfile( ...
    p.gngStudyDir,'GNG_parameter_study_follower.mat'));

fig = figure('Visible',figVisibility);

plotParameterStudy( ...
    followerStudy.Results, ...
    'Follower');

saveReportFigure(fig,p.figOut, ...
    '08_GNG_Follower_ParameterStudy');

if ~showFigures
    close(fig)
end


%% 9-12. FINAL ATTRACTOR GNG RESULTS


Adata = load(fullfile(p.gngOut,'VocabularyGNGA.mat'),'net');

%% Attractor topology

fig = figure('Visible',figVisibility);

PlotResults(Adata.net.data,Adata.net.w,Adata.net.C);

title(['Attractor GNG Topology - ' ...
       num2str(Adata.net.N) ' States'])

saveReportFigure(fig,p.figOut,'09_GNG_Attractor_Topology');

if ~showFigures
    close(fig)
end


%% Attractor vocabulary

fig = figure('Visible',figVisibility);

plotVocabulary(Adata.net,'Attractor GNG Vocabulary');

saveReportFigure(fig,p.figOut,'10_GNG_Attractor_Vocabulary');

if ~showFigures
    close(fig)
end


%% Attractor transition matrix

fig = figure('Visible',figVisibility);

plotTransitionMatrix( ...
    Adata.net.transitionMat, ...
    'Attractor GNG Transition Matrix');

saveReportFigure(fig,p.figOut, ...
    '11_GNG_Attractor_TransitionMatrix');

if ~showFigures
    close(fig)
end


%% Attractor parameter study

attractorStudy = load(fullfile( ...
    p.gngStudyDir,'GNG_parameter_study_attractor.mat'));

fig = figure('Visible',figVisibility);

plotParameterStudy( ...
    attractorStudy.Results, ...
    'Attractor');

saveReportFigure(fig,p.figOut, ...
    '12_GNG_Attractor_ParameterStudy');

if ~showFigures
    close(fig)
end


%% LOAD FINAL MJPF DATA

Mtest = load(fullfile( ...
    p.mjpfOut, ...
    'abn_test_follower_traj10.mat'), ...
    'estimationAbn');

estimationAbn = Mtest.estimationAbn;

UTest = load(fullfile( ...
    p.umkfOut,'dataFollowerTest.mat'),'data');

testingData = UTest.data.MMCell{trajectoryNum};

trainingData = cell2mat(UF.data.MMCell');


%% 13. MJPF ABNORMALITY MEASURES


fig = figure('Visible',figVisibility);

subplot(6,1,[1 2])

scatter(trainingData(:,1),trainingData(:,2),8,'r')
hold on
scatter(testingData(:,1),testingData(:,2),15,'b','filled')

title(['MJPF - Testing Trajectory ' num2str(trajectoryNum)])
xlabel('x')
ylabel('y')

legend('Normal training data','Testing trajectory')

grid on


subplot(6,1,3)

plot(estimationAbn.CLA(2:end),'-r')

title('CLA')
grid on


subplot(6,1,4)

plot(estimationAbn.CLB(2:end),'-r')

title('CLB')
grid on


subplot(6,1,5)

plot(estimationAbn.sommaKLD_simmetrica(2:end),'-r')

title('KLDA')
grid on


subplot(6,1,6)

plot(estimationAbn.mean_error(2:end),'-r')

title('Mean Error')
xlabel('Time instant')

grid on

saveReportFigure(fig,p.figOut, ...
    '13_MJPF_Anomaly_Measures_Traj10');

if ~showFigures
    close(fig)
end


%% 14. MJPF OBSERVATION VS PREDICTION VS UPDATE


averageState = F.net.nodesMean_Pos;
averageDiv   = F.net.nodesMean_Vel;
radiusState  = F.net.nodesRadAccept_Pos;

pred = estimationAbn.TrajPred(:,:,end);
upd  = estimationAbn.TrajUpdate(:,:,end);

fig = figure('Visible',figVisibility);

hold on


%% Cluster labels

labels = cellstr(num2str((1:F.net.N)'));

text( ...
    averageState(:,1)+0.5, ...
    averageState(:,2)+0.5, ...
    labels);


%% Learned GNG motion

hCluster = quiver( ...
    averageState(:,1), ...
    averageState(:,2), ...
    averageDiv(:,1), ...
    averageDiv(:,2), ...
    'b', ...
    'AutoScale','off');


scatter( ...
    averageState(:,1), ...
    averageState(:,2), ...
    'ob');


%% Cluster radii

for k = 1:F.net.N

    x = averageState(k,1)-radiusState(k);
    y = averageState(k,2)-radiusState(k);

    rectangle( ...
        'Position', ...
        [x y 2*radiusState(k) 2*radiusState(k)], ...
        'Curvature',[1 1], ...
        'LineStyle',':');

end


%% Observation

hObs = quiver( ...
    testingData(:,1), ...
    testingData(:,2), ...
    testingData(:,3), ...
    testingData(:,4), ...
    'r', ...
    'AutoScale','off');


%% Prediction

hPred = quiver( ...
    pred(1,:)', ...
    pred(2,:)', ...
    pred(3,:)', ...
    pred(4,:)', ...
    'k', ...
    'AutoScale','off');


scatter(pred(1,:),pred(2,:),'+k');


%% Update

hUpd = quiver( ...
    upd(1,:)', ...
    upd(2,:)', ...
    upd(3,:)', ...
    upd(4,:)', ...
    'g', ...
    'AutoScale','off');


scatter(upd(1,:),upd(2,:),'+g');


xlabel('x')
ylabel('y')

title('MJPF Observation vs Prediction vs Update')

legend( ...
    [hCluster hObs hPred hUpd], ...
    {'Learned cluster motion', ...
     'Observation', ...
     'Prediction', ...
     'Update'});

grid on
box on

saveReportFigure(fig,p.figOut, ...
    '14_MJPF_Observation_Prediction_Update_Traj10');

if ~showFigures
    close(fig)
end


%% 15. FINAL FULL-TRAINING THRESHOLD COMPARISON


Mtrain = load(fullfile( ...
    p.mjpfOut, ...
    'abn_train_all_follower.mat'), ...
    'trainAll');

trainAll = Mtrain.trainAll;


%% Full normal-training distributions

trainMean = trainAll.mean_error;
trainCLA  = trainAll.CLA;
trainCLB  = trainAll.CLB;
trainKLD  = trainAll.KLDA;


%% Threshold = mean + 3 standard deviations

kThreshold = 3;

thresholdMean = ...
    mean(trainMean) + kThreshold*std(trainMean);

thresholdCLA = ...
    mean(trainCLA) + kThreshold*std(trainCLA);

thresholdCLB = ...
    mean(trainCLB) + kThreshold*std(trainCLB);

thresholdKLD = ...
    mean(trainKLD) + kThreshold*std(trainKLD);


%% Testing results

testMean = estimationAbn.mean_error(2:end);
testCLA  = estimationAbn.CLA(2:end);
testCLB  = estimationAbn.CLB(2:end);
testKLD  = estimationAbn.sommaKLD_simmetrica(2:end);


%% UMKF comparison

abnUMKF = ...
    UTest.data.MMCell{trajectoryNum}(:,3:4);

abnUMKF_meaned = ...
    mean(abs(abnUMKF),2);


fig = figure('Visible',figVisibility);


subplot(5,1,1)

plot(abnUMKF_meaned(2:end),'-b')

title(['Averaged Error (UMKF - Testing Trajectory ' ...
       num2str(trajectoryNum) ')'])

grid on


subplot(5,1,2)

plot(testMean,'-r')

hold on

yline(thresholdMean,'--m','Threshold')

title('Averaged Error (MJPF)')

legend( ...
    'Testing trajectory', ...
    'Threshold from all training data');

grid on


subplot(5,1,3)

plot(testCLA,'-r')

hold on

yline(thresholdCLA,'--m','Threshold')

title('CLA (MJPF)')

legend( ...
    'Testing trajectory', ...
    'Threshold from all training data');

grid on


subplot(5,1,4)

plot(testCLB,'-r')

hold on

yline(thresholdCLB,'--m','Threshold')

title('CLB (MJPF)')

legend( ...
    'Testing trajectory', ...
    'Threshold from all training data');

grid on


subplot(5,1,5)

plot(testKLD,'-b')

hold on

yline(thresholdKLD,'--m','Threshold')

title('KLDA (MJPF)')

xlabel('Time instant')

legend( ...
    'Testing trajectory', ...
    'Threshold from all training data');

grid on


saveReportFigure(fig,p.figOut, ...
    '15_MJPF_Final_Threshold_Comparison_Traj10');

if ~showFigures
    close(fig)
end


%% FINAL SUMMARY


fprintf('\n============================================\n');
fprintf('FINAL REPORT FIGURES GENERATED\n');
fprintf('============================================\n');

fprintf('\nSaved to:\n%s\n',p.figOut);

fprintf('\nFinal model configuration:\n');
fprintf('UMKF sigma_a          = 0.2\n');
fprintf('UMKF r1               = 0.1\n');
fprintf('Follower GNG states   = %d\n',F.net.N);
fprintf('Attractor GNG states  = %d\n',Adata.net.N);
fprintf('MJPF particles        = 20\n');

fprintf('\nFinal MJPF thresholds:\n');
fprintf('Mean Error = %.4f\n',thresholdMean);
fprintf('CLA        = %.4f\n',thresholdCLA);
fprintf('CLB        = %.4f\n',thresholdCLB);
fprintf('KLDA       = %.4f\n',thresholdKLD);

fprintf('\n============================================\n');


%% LOCAL FUNCTIONS


function saveReportFigure(fig,outFolder,fileName)

    saveFigFiles = false; % Set true to also export MATLAB .fig files

    if saveFigFiles
        savefig(fig, ...
            fullfile(outFolder,[fileName '.fig']));
    end

    exportgraphics(fig, ...
        fullfile(outFolder,[fileName '.png']), ...
        'Resolution',300);

end


function [x,y] = validXY(X,Y)

    mask = ...
        isfinite(X) & ...
        isfinite(Y) & ...
        ~(X==0 & Y==0);

    x = X(mask);
    y = Y(mask);

end


function innovations = runNFF(Y,A,H,Q,R)

    innovations = zeros(size(Y,2),2);

    for j = 1:size(Y,2)

        if j == 1

            m = [Y(1,1) Y(2,1) 0 0]';

            P = diag([0.1 0.1 0.1 0.1]);

        end

        [m,P] = kf_predict(m,P,A,Q);

        [m,P,~,inn] = ...
            kf_update(m,P,Y(:,j),H,R);

        innovations(j,:) = inn';

    end

end


function plotVocabulary(net,plotTitle)

    colors = colorcube(net.N);

    assignments = net.Discrete_data;

    scatter( ...
        net.data(:,1), ...
        net.data(:,2), ...
        25, ...
        colors(assignments,:), ...
        '.');

    hold on

    scatter( ...
        net.nodesMean(:,1), ...
        net.nodesMean(:,2), ...
        180, ...
        '+k', ...
        'LineWidth',1.5);

    quiver( ...
        net.nodesMean(:,1), ...
        net.nodesMean(:,2), ...
        net.nodesMean(:,3), ...
        net.nodesMean(:,4), ...
        'r', ...
        'LineWidth',1.5, ...
        'AutoScale','on', ...
        'AutoScaleFactor',0.4);

    labels = cellstr(num2str((1:net.N)'));

    text(net.w(:,1),net.w(:,2),labels);

    xlabel('x')
    ylabel('y')

    title(plotTitle)

    grid on
    box on

end


function plotTransitionMatrix(T,plotTitle)

    imagesc(T)

    colorbar

    caxis([0 1])

    xlabel('Next state')
    ylabel('Current state')

    title(plotTitle)

    N = size(T,1);

    if N <= 25
        tickStep = 1;
    else
        tickStep = 2;
    end

    xticks(1:tickStep:N)
    yticks(1:tickStep:N)

    axis square

end


function plotParameterStudy(Results,entityName)

    subplot(1,2,1)

    errorbar( ...
        Results.NumberOfNodes, ...
        Results.MeanVelocityCovariance, ...
        Results.StdVelocityCovariance, ...
        '-o', ...
        'LineWidth',1.5);

    xlabel('Number of GNG nodes')
    ylabel('Mean velocity covariance')

    title([entityName ' - Cluster Compactness'])

    grid on


    subplot(1,2,2)

    errorbar( ...
        Results.NumberOfNodes, ...
        Results.MeanNormalizedEntropy, ...
        Results.StdNormalizedEntropy, ...
        '-o', ...
        'LineWidth',1.5);

    xlabel('Number of GNG nodes')
    ylabel('Normalized transition entropy')

    title([entityName ' - Transition Entropy'])

    grid on

end
