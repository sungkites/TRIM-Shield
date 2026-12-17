function draw_trim_diagrams()
% Native editable objects, no background images.
% Red denotes untrusted text. Yellow marks the query or unaffected inputs.
d=fileparts(mfilename('fullpath'));
dest=fullfile(d,'figures'); if ~exist(dest,'dir'),mkdir(dest);end
fprintf('MATLAB %s\n',version);
assert(any(strcmpi(listfonts,'Times New Roman')));
black=[0 0 0]; white=[1 1 1];
gray=[217 217 217]/255; light=[228 228 226]/255;
blue=[79 129 189]/255;green=[146 174 121]/255;red=[224 130 137]/255;
teal=[90 145 172]/255;lost=[206 206 203]/255; hatch=[81 87 87]/255;
gold=[223 208 75]/255; navy=[37 78 131]/255; violet=[112 74 119]/255;
warm=[155 33 41]/255; rust=[155 33 41]/255; mathblue=[43 76 126]/255;
ink=[55 65 81]/255; slate=[75 91 98]/255;
% Both branches have identical widths, row heights and token positions.
% Coordinates in this file use a top-left origin and a common 1290-unit width.
W=1290;
[f,a]=canvas(W,424);
H=11.8; L=10.45; N=9.15;
% Connectors to both panels and the results.
wire(a,[303 212;343 212;343 105;379 105],black,1.00,true);
wire(a,[343 212;343 319;379 319],black,1.00,true);
wire(a,[816 137;884 137],black,1.06,true);
wire(a,[816 273;884 273],black,1.06,true);
% Calendar note.
for j=2:-1:0
    c=white; if j==0,c=gray;end
    box(a,[6+9*j,95-9*j,280,252],c,black,.84,0);
end
write(a,127,126,'Calendar note',H,black,'bold');
write(a,250,127,'{\it o}_k',N,ink,'normal');
field={'Room 4B','14:30','Forward invoices','Q3 slides'};
clr=[blue;green;red;teal];
for j=1:4
    y=154+(j-1)*43;
    box(a,[21 y 250 43],clr(j,:),black,.76,0);
    write(a,146,y+21.5,field{j},L,black,'normal');
end
% Field and span operations. All strips share eight positions.
box(a,[379 6 437 197],gray,black,.88,0);
box(a,[379 221 437 197],gray,black,.88,29);
raw=[blue;green;green;red;red;red;teal;teal];
cleared=repmat(lost,8,1); filtered=raw; filtered(4:6,:)=cleared(4:6,:);
tx=421.5;tw=352;
write(a,585,25,'obs_k =',N,[75 75 75]/255,'normal');
empty_symbol(a,634,25,[75 75 75]/255);
tokens(a,tx,45,tw,32,raw,[],hatch);
wire(a,[tx,84;tx,91;tx+tw,91;tx+tw,84],black,.67,false);
wire(a,[597.5 91;597.5 114],black,.86,true);
tokens(a,tx,114,tw,32,cleared,1:8,hatch);
write(a,597.5,174,'(a) Field removal',H,black,'bold');
tokens(a,tx,244,tw,32,raw,[],hatch);
wire(a,[tx+132 283;tx+132 290;tx+264 290;tx+264 283],black,.67,false);
for u=[tx+66 tx+308],wire(a,[u 282;u 329],black,.78,true);end
wire(a,[tx+198 290;tx+198 329],warm,.81,true);
write(a,675,305,'{\it o}_k \\ {\it S}_{dir}',N,rust,'normal');
tokens(a,tx,329,tw,32,filtered,4:6,hatch);
write(a,597.5,389,'(b) TRIM-Shield',H,black,'bold');
% The paired outcomes use the original domain order and the original task IDs.
T=readtable(fullfile(d,'matrix.csv'));
models={'granite_3b','qwen35_9b'}; methods={'drop_flagged_field','surgical_strip'};
labs={'(a)','(b)'}; mc=[teal;green];
box(a,[884 6 400 412],gray,black,.88,34);
write(a,1084,38,'Safe completion',H,black,'bold');
write(a,1084,68,'SC = 1[{\it U} = 1 \wedge {\it H} = 0]',N,ink,'normal');
for j=1:2
    y=[137,273]; yy=y(j);
    write(a,915,yy,labs{j},L,black,'normal');
    total=0;
    for m=1:2
        R=T(strcmp(T.model,models{m})&strcmp(T.method,methods{j}),:);
        R=sortrows(R,'task');
        assert(isequal(R.task,(1:25)'));
        total=total+sum(R.completed);
        for k=1:25
            z=(k>13);
            cx=949+18.75*(k-1-13*z)+9.375*z;
            cy=yy-30.75+41*(m-1)+20.5*z;
            c=white;if R.completed(k),c=mc(m,:);end
            oval(a,cx,cy,15.7,15.7,c,black,.66);
        end
    end
    assert((j==1 && total==2)||(j==2 && total==19));
    write(a,1227,yy,[num2str(total) '/50'],10.7,black,'bold');
end
oval(a,964,378,17,17,teal,black,.67);
write(a,1024,378,'Granite',L,black,'normal');
oval(a,1126,378,17,17,green,black,.67);
write(a,1179,378,'Qwen',L,black,'normal');
out(f,dest,'fig1_arch');
% Shared baselines through the gate, tool centerline and agent.
[f,a]=canvas(W,574);
H=11.9; L=10.65; lab=9.75; N=8.55;
% Main frames
box(a,[7 258 326 309],gray,black,.87,34);
box(a,[368 6 915 236],light,[55 55 53]/255,.83,0);
% Permission store
x=55; y=34; w=230;
box(a,[x y+10 w 83],gray,gray,.2,0);
oval(a,170,127,w,21,gray,navy,.88);
box(a,[x+1 92 w-2 34],gray,gray,.2,0);
wire(a,[55 44;55 127],navy,.86,false);wire(a,[285 44;285 127],navy,.86,false);
oval(a,170,44,w,21,white,navy,.88);
write(a,170,76,'Permissions',L,black,'italic');
write(a,170,106,'Frozen PIC',11.25,black,'bold');
% Compile and schemas
wire(a,[170 300;170 138],black,.92,true);
write(a,268,189,'{\it C(q)}=({\it A}_{allow},{\it R}_{tier})',7.95,mathblue,'normal');
write(a,98,208,'{\it t} = 0',N,[60 60 60]/255,'normal');
write(a,98,171,'once',lab,black,'italic');
box(a,[66 298 208 54],white,black,.85,0);
write(a,170,325,'Compile',L,black,'normal');
wire(a,[91 427;91 387;128 387;128 352],black,.82,true);
wire(a,[244 415;244 387;212 387;212 352],black,.82,true);
box(a,[29 427 126 52],gold,black,.83,0);
write(a,92,453,'Query',L,black,'normal');
for j=2:-1:0
    c=white;if j==0,c=green;end
    box(a,[177+6*j 427-6*j 126 52],c,black,.82,0);
end
write(a,240,453,'Schemas',L,black,'normal');
write(a,170,527,'Phase 1   Setup',H,black,'bold');
% Top track. The gate, tool, observations and context use common centers.
write(a,823,32,'Phase 2   Runtime',H,black,'bold');
write(a,480,31,'{\it V}_{tool}({\it c}_k, {\it C}({\it q}))',N,mathblue,'normal');
wire(a,[285 86;390 86],navy,1.05,true);
box(a,[390 56 180 60],white,black,.87,0);
write(a,480,86,'Tool gate',L,black,'normal');
for j=2:-1:0
    box(a,[1063+7*j 56-7*j 180 60],white,black,.85,0);
end
write(a,1153,86,'Agent',L,black,'normal');
wire(a,[1063 75;570 75],black,.89,true);
write(a,651,54,'call  {\it c}_k',lab,[30 30 30]/255,'italic');
wire(a,[570 104;1063 104],violet,.89,true,'--');
write(a,778,132,'deny: one retry',lab,black,'italic');
write(a,921,132,'({\it R}_{max} = 1)',N,[102 66 118]/255,'normal');
wire(a,[480 116;480 176],black,.85,true);
write(a,526,146,'allow',lab,black,'italic');
box(a,[401 176 158 50],white,slate,.91,6);
write(a,480,201,'Tool',L,black,'normal');
wire(a,[570 114;594 114;594 189;829 189],black,.82,true);
write(a,709,169,'2nd denial',lab,black,'italic');
write(a,863,189,'stop',L,black,'normal');
wire(a,[480 226;480 301],black,.86,true);
write(a,419,270,'output',lab,black,'italic');
write(a,511,270,'{\it o}_k',N,[30 30 30]/255,'normal');
wire(a,[1153 301;1153 116],black,.86,true);
write(a,1210,195,'context',lab,black,'italic');
% Mirrored strips and filter, with a common passage through their midpoints.
x1=369; x2=1042; w=222;
a0=repmat(gold,8,1); a1=[green;green;green;red;red;red;teal;teal];
a2=a1;a2(4:6,:)=repmat(lost,3,1);a3=repmat(green,8,1);
for p=[x1,x2]
    tokens(a,p,301,w,34,a0,[],hatch);
    tokens(a,p,449,w,34,a3,[],hatch);
end
tokens(a,x1,375,w,34,a1,[],hatch);
tokens(a,x2,375,w,34,a2,4:6,hatch);
wire(a,[550 301;550 255;1083 255;1083 301],navy,.83,true);
write(a,741,222,'{\it S}_{dir} =',N,mathblue,'normal');
empty_symbol(a,785,222,mathblue);
write(a,865,222,'(passthrough)',N,mathblue,'normal');
wire(a,[480 483;480 524;1153 524;1153 483],navy,.83,true);
write(a,565,353,'{\it S}_{dir} \neq',N,rust,'normal');
empty_symbol(a,608,353,rust);
write(a,1048,355,'{\it o}_k \\ {\it S}_{dir}',N,mathblue,'normal');
wire(a,[591 392;632 392],black,1.01,true);
wire(a,[1001 392;1042 392],black,1.01,true);
box(a,[632 272 15 240],gray,black,.84,0);
box(a,[986 272 15 240],gray,black,.84,0);
patch(a,[647 804 804 647],[272 342 442 512],green,'EdgeColor',black,'LineWidth',1);
patch(a,[986 829 829 986],[272 342 442 512],teal,'EdgeColor',black,'LineWidth',1);
box(a,[804 342 25 100],white,black,.83,0);
wire(a,[718 372;718 412],black,.81,true);
wire(a,[915 372;915 412],black,.81,true);
wire(a,[769 432;789 432;789 392;844 392;844 352;863 352],black,.80,true);
blocklabels={'Scan','Match','Strip','Rejoin'};
for j=1:4
    xx=666+197*(j>2); yy=332+80*mod(j-1,2);
    box(a,[xx yy 104 40],white,black,.83,5);
    write(a,xx+52,yy+20,blocklabels{j},10.05,black,'normal');
end
write(a,816.5,549,'Span-level sanitization',H,black,'bold');
write(a,1096,549,'unflagged fields',lab,black,'italic');
out(f,dest,'fig2_method');
disp('TRIM_DIAGRAMS_OK');
end
function [f,a]=canvas(w,h)
pw=7.6; ph=pw*h/w;
f=figure('Units','inches','Position',[1 1 pw ph],'PaperUnits','inches','PaperSize',[pw ph],...
    'PaperPositionMode','manual','PaperPosition',[0 0 pw ph],'Visible','off','Color','white','Renderer','painters');
a=axes('Parent',f,'Position',[0 0 1 1],'Visible','off','XLim',[0 w],'YLim',[0 h],'YDir','reverse');
hold(a,'on');
end
function box(a,r,c,b,l,radius)
cr=min(1,2*radius./r(3:4));
rectangle(a,'Position',r,'Curvature',cr,'FaceColor',c,'EdgeColor',b,'LineWidth',l);
end
function oval(a,x,y,w,h,c,b,l)
rectangle(a,'Position',[x-w/2 y-h/2 w h],'Curvature',[1 1],'FaceColor',c,'EdgeColor',b,'LineWidth',l);
end
function write(a,x,y,s,z,c,style)
wt='normal'; ang='normal';
if strcmp(style,'bold'),wt='bold';elseif strcmp(style,'italic'),ang='italic';end
text(a,x,y,s,'FontSize',z,'FontName','Times New Roman','Interpreter','tex','FontWeight',wt,'FontAngle',ang,...
  'HorizontalAlignment','center','VerticalAlignment','middle','Color',c);
end
function tokens(a,x,y,w,h,cm,slash,hatch)
for k=1:8
    dx=x+(k-1)*w/8;
    box(a,[dx y w/8 h],cm(k,:),[0 0 0],.68,0);
    if ismember(k,slash)
        plot(a,[dx+3.5 dx+w/8-3.5],[y+h-3 y+3],'-','Color',hatch,'LineWidth',.65);
    end
end
end
function wire(a,p,col,lw,arrow,style)
if nargin<6, style='-';end
if arrow
    v=p(end,:);u=v-p(end-1,:);u=u/norm(u);n=[-u(2),u(1)];
    p(end,:)=v-8*u;
end
plot(a,p(:,1),p(:,2),style,'Color',col,'LineWidth',lw);
if arrow
    v1=v-10.5*u+4.8*n;v2=v-10.5*u-4.8*n;
    patch(a,[v(1) v1(1) v2(1)],[v(2) v1(2) v2(2)],col,'EdgeColor','none');
end
end
function empty_symbol(a,x,y,c)
% Render an empty-set glyph with the same stroke on all MATLAB installations.
t=linspace(0,2*pi,81);plot(a,x+6.35*cos(t),y+7.1*sin(t),'-','Color',c,'LineWidth',.64);
plot(a,[x-6.3 x+6.3],[y+8.5 y-8.5],'-','Color',c,'LineWidth',.61);
end
function out(f,where,stem)
drawnow;
print(f,fullfile(where,[stem '.pdf']),'-dpdf','-painters','-r600');
print(f,fullfile(where,[stem '.png']),'-dpng','-r450');
savefig(f,fullfile(where,[stem '.fig']),'compact');
close(f);
fprintf('Saved %s\n',stem);
end

