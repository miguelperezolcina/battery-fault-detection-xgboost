% Figura de la batería

close all
A = zeros(3,3);

A(1,1) = out.logsout{46}.Values.Data(end);
A(1,2) = out.logsout{47}.Values.Data(end);
A(1,3) = out.logsout{48}.Values.Data(end);
A(2,1) = out.logsout{49}.Values.Data(end);
A(2,2) = out.logsout{50}.Values.Data(end);
A(2,3) = out.logsout{51}.Values.Data(end);
A(3,1) = out.logsout{52}.Values.Data(end);
A(3,2) = out.logsout{53}.Values.Data(end);
A(3,3) = out.logsout{54}.Values.Data(end);

imagesc(A);
colorbar;
axis off