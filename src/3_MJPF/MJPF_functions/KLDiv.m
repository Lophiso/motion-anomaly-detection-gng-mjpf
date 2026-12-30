function dist = KLDiv(P, Q)
%KLDIV Compute D_KL(P || Q) in nats for each row of P.
% Normalize each row to unit mass. A single row of Q can serve all rows of P.

if size(P, 2) ~= size(Q, 2)
    error('the number of columns in P and Q should be the same');
end
if ~all(isfinite(P(:))) || ~all(isfinite(Q(:)))
    error('the inputs contain non-finite values!');
end
if size(Q, 1) ~= 1 && size(Q, 1) ~= size(P, 1)
    error('Q must have one row or the same number of rows as P.');
end

pMass = P ./ sum(P, 2);
qMass = Q ./ sum(Q, 2);
contribution = pMass .* log(pMass ./ qMass);

% An undefined term contributes zero, including when P has no mass in a bin.
contribution(isnan(contribution)) = 0;
dist = sum(contribution, 2);
end
