% demo.m — matlab-revival prototype demo (MATLAB syntax subset)
% Matrix operations
A = [1 2; 3 4];
B = [5 6; 7 8];
disp('A * B =')
disp(A * B)
disp('A .* B =')
disp(A .* B)
disp('A transpose =')
disp(A')
disp('A(1,2) =')
disp(A(1,2))
disp('range 1:2:9 =')
disp(1:2:9)

% Loop + condition
s = 0;
for i = 1:10
    s = s + i;
end
disp('sum 1..10 =')
disp(s)
if s > 50
    disp('s is greater than 50')
else
    disp('s is not greater than 50')
end

% IE toolbox: EOQ  (D=10000/yr, S=50/order, H=2/unit/yr -> Q* = 707.1)
Q = eoq(10000, 50, 2);
disp('EOQ Q* =')
disp(Q)

% IE toolbox: M/M/1 (lambda=8, mu=10 -> rho=0.8, L=4, Lq=3.2, W=0.5, Wq=0.4)
r = mm1(8, 10);
disp('M/M/1 [rho L Lq W Wq] =')
disp(r)

% IE toolbox: LP  min -3x1 -5x2  s.t. x1<=4, 2x2<=12, 3x1+2x2<=18, x>=0
% optimum x = [2; 6], objective -36
f = [-3; -5];
Aineq = [1 0; 0 2; 3 2];
bineq = [4; 12; 18];
x = linprog(f, Aineq, bineq);
disp('LP optimum x =')
disp(x)
disp('LP objective =')
disp(f' * x)
