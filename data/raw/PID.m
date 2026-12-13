clear all;
clc
syms s1

num = 1;

G = tf([1], [1 5 3]); %Função de transferência da Planta
H = 1;                %Realimentação unitária

%Kp = [10,50,100,150,200,250,300];
%Ki = [2,14,30,40,50,60,70];
%Kd = [1,3,5,7,11,13,15];

%Kp = [10:10:1000];
%Ki = [2:4:400];
%Kd = [1:1:100];
%Kp = 50;
%Ki = 14;
%Kd = 3;

%simulação das curvas transitórias
Kp = 0.5+(50-0.5)*rand(1,1000);
Ki = 0.2+(10-0.2)*rand(1,1000);
Kd = 0.1+(5-0.1)*rand(1,1000);
[nl,nk]=size(Kp);

C = pid(Kp, Ki, Kd); % Controlador PID
T = feedback(C*G,H,-1);
opt = stepDataOptions('InputOffset',0,'StepAmplitude',1);% limites do step
[a1 a2]=size(T);
tempo = (0.0:0.0001:6.0)';

for i=1:nk
%saída do PID
 [Y1,t1] = step(T(:,:,1,i),tempo,opt);
 Y(:,i)=Y1;
 t(:,i)=t1;
 [x1,w1]=size(t);
 Yinf(i) = Y(x1,i); %Valor de regime permanente
 M(i)=mean(Yinf(i));
 Ymax(i) = max(Y(:,i)); %Valor máximo
 Ovs(i) = abs(Ymax(i) - Yinf(i));% overshoot de cada curva
end

DezPorCento = Yinf*0.10;
NoventaPorCento = Yinf*0.90;
UmPorCento = Yinf*0.01;
DoisPorCento = Yinf*0.02;

t1 = 0;
t2 = 0;
tt = 0;
ta = 0;

for i = 1:length(t)
    if(Y(i) >= DezPorCento)
        Y(i)
        t1 = t(i);
        break
    end
end

for i = 1:length(t)
    if(Y(i) >= NoventaPorCento)
        Y(i)
        t2 = t(i);
        break
    end
end

ts = t2 - t1; %tempo de subida

% 2 Por cento do valor de regime es
for i = 1:length(t)
    if(Y(i) >= UmPorCento)
        Y(i)
        tt = t(i); % tempo de transporte
        break
    end
end

for i = length(t):-1:1
    if(abs(Yinf - Y(i)) >= DoisPorCento)
        Y(i)
        ta = t(i); %tempo de acomodação
        break
    end
end

plot(t, Y)
grid on;
