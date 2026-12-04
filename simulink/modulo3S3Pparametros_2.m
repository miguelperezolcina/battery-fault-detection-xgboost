%% Battery parameters

%%CIRCUITO PACK

% Circuito térmico
Tamb=298;

%% CIRCUITO CELDAS

%Dimensiones
L=65e-3; %m
D=18e-3; %m
m=50e-3; %kg

AL=pi*D*L;
AT=pi*D^2/4;

% Circuito electrico
SOC=[0, .1, .25, .5, .75, .9, 1];
T=[278,293,313];
OCV=[3.49, 3.5, 3.51; 3.55, 3.57, 3.56; 3.62, 3.63, 3.64; 3.71, 3.71, 3.72; 3.91, 3.93, 3.94; 4.07, 4.08, 4.08; 4.19, 4.19, 4.19];
R0=0.01.*ones(7,3);
R1=0.01.*ones(7,3);
% R0=[.0117, .0085, .009; .011, .0085, .009; .0114, .0087, .0092; .0107, .0082, .0088; .0107, .0083, .0091; .0113, .0085, .0089; .0116, .0085, .0089];
% R1=[.0109, .0029, .0013; .0069, .0024, .0012; .0047, .0026, .0013; .0034, .0016, .001; .0033, .0023, .0014; .0033, .0018, .0011; .0028, .0017, .0011]; 
tau1=[20, 36, 39; 31, 45, 39; 109, 105, 61; 36, 29, 26; 59, 77, 67; 40, 33, 29; 25, 39, 33];
C1=tau1./R1;

% Circuito Temperatura

Mt=50/1000; %kg
Cp=1000; %(J/(K*kg))

h=5; %(W/m^2*K)
Rt=1/(h*(AL+2*AT));

Rlat=4/(h*AL);
Rtap=1/(h*AT);
Rint=100;

Requ=1/((4/Rlat)+(2/Rtap));

% Circuito SOC
C=3.5;
SOC0=0;

%-----------------------------------------------------------
%% Battery parameters

%%CIRCUITO PACK

% Circuito térmico
Tamb_sano=298;

% Intensidad

final_value_i = -3.5*3;
final_value_s1 = 0.5;
final_value_s2 = 0.5;
final_value_s3 = 0.5;
final_value_b = 0.5;
step_time_s1 = 2000;
step_time_s2 = 2000;
step_time_s3 = 2000;
step_time_b = 2000;


%% CIRCUITO CELDAS

%Dimensiones
L_sano=65e-3; %m
D_sano=18e-3; %m
m_sano=50e-3; %kg

AL_sano=pi*D_sano*L_sano;
AT_sano=pi*D_sano^2/4;

% Circuito electrico
SOC_sano=[0, .1, .25, .5, .75, .9, 1];
T_sano=[278,293,313];
OCV_sano=[3.49, 3.5, 3.51; 3.55, 3.57, 3.56; 3.62, 3.63, 3.64; 3.71, 3.71, 3.72; 3.91, 3.93, 3.94; 4.07, 4.08, 4.08; 4.19, 4.19, 4.19];
R0_sano=0.01.*ones(7,3);
R1_sano=0.01.*ones(7,3);
% R0=[.0117, .0085, .009; .011, .0085, .009; .0114, .0087, .0092; .0107, .0082, .0088; .0107, .0083, .0091; .0113, .0085, .0089; .0116, .0085, .0089];
% R1=[.0109, .0029, .0013; .0069, .0024, .0012; .0047, .0026, .0013; .0034, .0016, .001; .0033, .0023, .0014; .0033, .0018, .0011; .0028, .0017, .0011]; 
tau1_sano=[20, 36, 39; 31, 45, 39; 109, 105, 61; 36, 29, 26; 59, 77, 67; 40, 33, 29; 25, 39, 33];
C1_sano=tau1_sano./R1_sano;

% Circuito Temperatura

Mt_sano=50/1000; %kg
Cp_sano=1000; %(J/(K*kg))

h_sano=5; %(W/m^2*K)
Rt_sano=1/(h_sano*(AL_sano+2*AT_sano));

Rlat_sano=4/(h_sano*AL_sano);
Rtap_sano=1/(h_sano*AT_sano);
Rint_sano=100;

Requ_sano=1/((4/Rlat_sano)+(2/Rtap_sano));

% Circuito SOC
C_sano=3.5;
SOC0_sano=1;

% Intensidad

final_value_i_sano = 3.5*3;
