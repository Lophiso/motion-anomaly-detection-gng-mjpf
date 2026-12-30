%% Markov Jump Particle Filter function

function [outputArg1] = MJPF(TestingData, TrainingData, Vocabulary, N, doPlot)

%% Plotting option

% Disable plotting when MJPF is run repeatedly for batch calculations
if nargin < 5
    doPlot = true;
end

%% Inputs
% TestingData: testing generalized states
% Vocabulary contains:
% - Superstates
% - Mean and covariance of each superstate
% - Transition matrix and temporal transition matrices

transitionMatrix               = Vocabulary.transitionMat;
temporalTransitionMatrix       = Vocabulary.transMatsTime;
meanOfSuperStates              = Vocabulary.nodesMean;
covarianceOfSuperStates        = Vocabulary.nodesCov;
maxClustersTime                = Vocabulary.maxClustersTime;

%% Filtering parameters
% totalTestingTime: number of testing samples
% GSVDimension: dimension of the generalized state vector
% A: continuous-state transition matrix
% B: control-input matrix
% H: measurement model
% totNumOfSuperStates: number of superstates
% N: number of particles

totNumOfSuperStates = size(transitionMatrix,2);
totalTestingTime = size(TestingData, 2);
GSVDimension     = size(TestingData, 1);
A = [eye(GSVDimension/2),zeros(GSVDimension/2); ...
     zeros(GSVDimension/2),zeros(GSVDimension/2)];
B = [eye(GSVDimension/2);eye(GSVDimension/2)];
H = [eye(GSVDimension/2),zeros(GSVDimension/2); ...
     zeros(GSVDimension/2), eye(GSVDimension/2)];

%% Observation noise

% Gaussian observation noise: v ~ N(0,R)
Var_ONoise = 1;
Mu_ONoise  = 0;
Std_ONoise = sqrt(Var_ONoise)';

%% Initialize stored values

predicted_superstate = zeros(N,totalTestingTime);
predicted_state      = zeros(GSVDimension, totalTestingTime, N);
predicted_cov_state  = zeros(GSVDimension, GSVDimension, totalTestingTime, N);
updated_state        = zeros(GSVDimension, totalTestingTime, N);
updated_cov_state    = zeros(GSVDimension, GSVDimension, totalTestingTime, N);

w = zeros(1,N);

beginTimeForPlot = 2;

%% MJPF procedure

for i = 1:1:totalTestingTime

    % Gaussian observation noise
    ONoise = Std_ONoise * randn(GSVDimension,totalTestingTime) + ...
             Mu_ONoise*ones(GSVDimension,totalTestingTime);

    % Observation-noise covariance
    R = cov(ONoise');

    %% Initial step

    if i == 1
        for n = 1:1:N

            predicted_state(:,i,n) = mvnrnd(TestingData(:,1),R)';
            predicted_cov_state_initial = R;
            t(n) = 1;
            weightscoeff(n,i) = 1/N;

            % First measurement
            current_measurement = TestingData(:,i)';

            % Backward message toward the discrete level
            if n == 1
                probability_lamdaS(i,:) = calculateLamdaS(totNumOfSuperStates, current_measurement, ...
                    meanOfSuperStates, R, covarianceOfSuperStates);
            end

            probabilita = makedist('Multinomial','Probabilities',probability_lamdaS(i,:));
            predicted_superstate(n,i) = probabilita.random(1,1);

            %% Update step

            % Kalman-filter update
            [updated_state(:,i,n), updated_cov_state(:,:,i,n)] =...
                kf_update(predicted_state(:,i,n), predicted_cov_state_initial, current_measurement', H, R);

            %% Abnormality measurements

            % Continuous-level CLA
            CLA(n,i) = bhattacharyyadistance(predicted_state(:,i,n)',...
                current_measurement, predicted_cov_state_initial, R);

            % Continuous-level CLB
            CLB(n,i) = bhattacharyyadistance(predicted_state(:,i,n)',...
                meanOfSuperStates(predicted_superstate(n,i),:),predicted_cov_state_initial,...
                covarianceOfSuperStates{1,predicted_superstate(n,i)});

            % Update particle weight
            w(n) = weightscoeff(n,i)*probability_lamdaS(i,predicted_superstate(n,i));

        end

        %% Histogram before update

        for ii = 1:totNumOfSuperStates
            elements = find(ii == predicted_superstate(:,i));
            histogram_before_update(ii,i) = length(elements);
        end

        %% Particle-filter resampling

        w = w/sum(w);
        pd = makedist('Multinomial','Probabilities',w);
        swap_index = pd.random(1,N);

        for n = 1:N
            predicted_state_resampled(:,i,n) = predicted_state(:,i,swap_index(n));
            predicted_superstate_resampled(n,i) = predicted_superstate(swap_index(n),i);
            updated_state_resampled(:,i,n) = updated_state(:,i,swap_index(n));
            updated_cov_state_resampled(:,:,i,n) = updated_cov_state(:,:,i,swap_index(n));
            CLA_resampled(n,i) = CLA(swap_index(n), i);
            CLB_resampled(n,i) = CLB(swap_index(n), i);
        end

        predicted_state = predicted_state_resampled;
        predicted_superstate = predicted_superstate_resampled;
        updated_state = updated_state_resampled;
        updated_cov_state = updated_cov_state_resampled;
        CLA = CLA_resampled;
        CLB = CLB_resampled;

        %% Histogram after update

        for ii = 1:totNumOfSuperStates
            elements = find(ii == predicted_superstate(:,i));
            histogram_after_update(ii,i) = length(elements);
        end

        weightscoeff(:,i+1) = 1/N;

        %% Discrete-level abnormality

        KLDA = KLD_Abnormality(totNumOfSuperStates, N, histogram_after_update(:, i)', transitionMatrix, probability_lamdaS(i,:));
        sommaKLD_simmetrica(1,i) = KLDA;

        %% Generalized errors

        [~, indexMaxLamdaS] = max(probability_lamdaS(i,:));
        discreteEvents_basedOn_LamdaS(i,1) = indexMaxLamdaS;

    end

    %% Prediction and update

    if i > 1

        for n = 1:1:N

            %% Discrete-level prediction

            % Transition probabilities from the previous superstate
            transitionMatRow = transitionMatrix(predicted_superstate(n,i-1),:);

            maxTimeCurrentCluster = maxClustersTime(predicted_superstate(n,i-1));

            if t(n) > 1 && t(n) <= maxTimeCurrentCluster

                % Temporal transition probabilities for the current duration
                curr_temporalTransitionMatrix = temporalTransitionMatrix{1, t(n)};
                temporalTransitionMatRow = curr_temporalTransitionMatrix(predicted_superstate(n,i-1),:);
                finalTransitionMatRow = (temporalTransitionMatRow + transitionMatRow)/2;
                finalTransitionMatRow = finalTransitionMatRow/sum(finalTransitionMatRow);

            elseif t(n) > 1 && t(n) > maxTimeCurrentCluster

                % Use the final available temporal transition matrix
                curr_temporalTransitionMatrix = temporalTransitionMatrix{1, maxTimeCurrentCluster};
                temporalTransitionMatRow = curr_temporalTransitionMatrix(predicted_superstate(n,i-1),:);

                % Increase transition uncertainty after an unusually long
                % residence time in the current cluster
                probability_passage_to_all = 1*abs(maxTimeCurrentCluster- t(n))/(N*maxTimeCurrentCluster/2);

                finalTransitionMatRow = (temporalTransitionMatRow + transitionMatRow)/2 + ...
                                         probability_passage_to_all;
                finalTransitionMatRow = finalTransitionMatRow/sum(finalTransitionMatRow);

            else
                finalTransitionMatRow = transitionMatRow;
            end

            % Predict next superstate
            probability = makedist('Multinomial','Probabilities',finalTransitionMatRow/sum(finalTransitionMatRow));
            predicted_superstate(n,i) = probability.random(1,1);

            if(predicted_superstate(n,i-1) == predicted_superstate(n,i))

                % Increase residence time in the current superstate
                t(n) = t(n) + 1;

            else

                % Reset residence time after a state transition
                t(n) = 1;

            end

            %% Histogram before update

            for ii = 1:totNumOfSuperStates
                elements = find(ii == predicted_superstate(:,i));
                histogram_before_update(ii,i) = length(elements);
            end

            %% Continuous-level prediction

            % Xt = A*Xt-1 + B*Ust-1 + wt
            currentState = updated_state(:,i-1,n);
            currentCov = updated_cov_state(:,:,i-1,n);

            U  = meanOfSuperStates(predicted_superstate(n,i-1),(GSVDimension/2)+1:GSVDimension)';
            Q2 = covarianceOfSuperStates{1, predicted_superstate(n,i-1)};

            [predicted_state(:,i,n), predicted_cov_state(:,:,i,n)] =...
                kf_predict(currentState, currentCov, A, Q2, B, U);

            %% Receive measurement

            current_measurement = TestingData(:,i)';

            %% Backward message toward the discrete level

            if n == 1
                probability_lamdaS(i,:) = calculateLamdaS_basedOn_Maha(...
                    totNumOfSuperStates, current_measurement, ...
                    meanOfSuperStates, R, covarianceOfSuperStates);
            end

            %% Abnormality measurements

            % Discrete-level abnormality
            KLDA = KLD_Abnormality(totNumOfSuperStates, N, histogram_after_update(:, i-1)', ...
                transitionMatrix, probability_lamdaS(i,:));
            sommaKLD_simmetrica(1,i) = KLDA;

            % Continuous-level CLA
            CLA(n,i) = bhattacharyyadistance(predicted_state(:,i,n)',...
                current_measurement, real(diag(topdm(predicted_cov_state(:,:,i,n)))).*eye(GSVDimension),R);

            % Continuous-level CLB compares the predicted state with the
            % distribution of the previous predicted superstate
            CLB(n,i) = bhattacharyyadistance(predicted_state(:,i,n)',...
                meanOfSuperStates(predicted_superstate(n,i-1),:), ...
                real(diag(topdm(predicted_cov_state(:,:,i,n)))).*eye(GSVDimension),...
                real(diag(topdm(covarianceOfSuperStates{1,predicted_superstate(n,i-1)}))).*eye(GSVDimension));

            %% Update step

            % Continuous-state update
            [updated_state(:,i,n), updated_cov_state(:,:,i,n)] =...
                kf_update(predicted_state(:,i,n), (predicted_cov_state(:,:,i,n)), current_measurement', H, (R));

            % Update particle weight
            w(n) = weightscoeff(n,i)*probability_lamdaS(i,predicted_superstate(n,i));

        end

        %% Particle-filter resampling

        w = w/sum(w);
        pd = makedist('Multinomial','Probabilities',w);

        swap_index = pd.random(1,N);

        for n = 1:N
            predicted_state_resampled(:,i,n)       = predicted_state(:,i,swap_index(n));
            predicted_cov_state_resampled(:,:,i,n) = predicted_cov_state(:,:,i,swap_index(n));
            predicted_superstate_resampled(n,i)    = predicted_superstate(swap_index(n),i);
            updated_state_resampled(:,i,n)         = updated_state(:,i,swap_index(n));
            updated_cov_state_resampled(:,:,i,n)   = updated_cov_state(:,:,i,swap_index(n));
            CLA_resampled(n,i) = CLA(swap_index(n), i);
            CLB_resampled(n,i) = CLB(swap_index(n), i);
        end

        predicted_state = predicted_state_resampled;
        predicted_cov_state = predicted_cov_state_resampled;
        predicted_superstate = predicted_superstate_resampled;
        updated_state = updated_state_resampled;
        updated_cov_state = updated_cov_state_resampled;
        CLA = CLA_resampled;
        CLB = CLB_resampled;

        %% Histogram after update

        for ii = 1:totNumOfSuperStates
            elements = find(ii == predicted_superstate(:,i));
            histogram_after_update(ii,i) = length(elements);
        end

        weightscoeff(:,i+1) = 1/N;

    end

    %% Store results

    innovations = predicted_state(:,i,:) - updated_state(:,i,:);
    EstimationAbn.mean_error(1,i) = mean(mean(abs(innovations(1:GSVDimension/2,:,:))));

    [~, minCLA] = min(CLA(:,i));
    EstimationAbn.CLA(1,i) = CLA(minCLA, i);

    [~, minCLB] = min(CLB(:,i));
    EstimationAbn.CLB(1,i) = CLB(minCLB, i);

    EstimationAbn.sommaKLD_simmetrica(1,i) = sommaKLD_simmetrica(1,i);
    EstimationAbn.predicted_superstate = predicted_superstate;
    EstimationAbn.winning_nodes(i) = predicted_superstate(minCLB, i);
    EstimationAbn.lambdas(i, :) = probability_lamdaS(i);

    [max_value, cluster_lambda_max ] = max(probability_lamdaS(i,:));
    EstimationAbn.clusters_lambda_max(i) = cluster_lambda_max;

    %% Plotting

    if doPlot && i == 1

        subplot(6,1,[1,2]);
        scatter(TrainingData(1,:), TrainingData(2,:),'r');
        hold on
        title('Figure 1: Trajectory')
        axis([-20 30 -15 40])

    elseif doPlot && i > beginTimeForPlot

        h = figure(1);
        h.Position =[544 63 787 898];

        % Trajectory
        subplot(6,1,[1,2]);
        hold on
        scatter(TestingData(1,i), TestingData(2,i),'b', 'filled')

        % CLA
        subplot(6,1,3);
        cla
        plot(EstimationAbn.CLA(beginTimeForPlot:i),'-r')
        title('CLA')

        % CLB
        subplot(6,1,4);
        cla
        plot(EstimationAbn.CLB(beginTimeForPlot:i),'-r')
        title('CLB')
        axis([1 totalTestingTime 0 20])

        % KLDA
        subplot(6,1,5);
        cla
        plot(sommaKLD_simmetrica(beginTimeForPlot:i),'-r')
        title('KLDA')

        % Mean Error
        subplot(6,1,6);
        cla
        plot(EstimationAbn.mean_error(beginTimeForPlot:i),'-r')
        title('Mean Error')

    end

end

%% Store predicted and updated trajectories

EstimationAbn.TrajPred   = predicted_state;
EstimationAbn.TrajUpdate = updated_state;

%% Output

outputArg1 = EstimationAbn;

end