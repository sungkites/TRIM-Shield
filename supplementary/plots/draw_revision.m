function draw_revision
set(0,'DefaultFigureVisible','off','DefaultAxesFontName','Times New Roman','DefaultTextFontName','Times New Roman');
C=[.80 .06 .12;.05 .28 .79;.80 .71 .02;.00 .53 .26]; mk='os^d';
A=dlmread('retention.csv',',');f=canvas(1.98);
tit={'(a) Affected field','(b) All fields','(c) Trace-free','(d) Both tests'};
for i=1:4
 ax=axes('Units','normalized','Position',[.079+(i-1)*.231 .245 .205 .59],'FontSize',8,'Box','on','Layer','top','GridLineStyle',':','GridAlpha',.42,'LineWidth',.65,'TickDir','in');
 hold on;grid on;box on
 y=A(i,2:5); den=A(i,1);
 for j=1:4
  x=100*y(j)/den;
  plot(ax,x,5-j,mk(j),'MarkerFaceColor',C(j,:),'MarkerEdgeColor',[.14 .14 .14],'MarkerSize',5.2,'LineWidth',.65);
  if x>57, offset=-5;al='right';else,offset=5;al='left';end
  text(x+offset,5-j,sprintf('%d/%d',y(j),den),'FontSize',8.45,'HorizontalAlignment',al,'VerticalAlignment','middle','BackgroundColor','w','Margin',.2);
 end
 set(ax,'xlim',[-5 105],'ylim',[.5 4.5],'xtick',0:25:100,'ytick',1:4,'yticklabel',{'Span','Expand','Recheck','Field'},'FontSize',8.2);
 if i~=1,set(ax,'yticklabel',{});end
 title(tit{i},'FontSize',9.1);xlabel('Responses (%)','FontSize',8.6)
end
publish(f,'fig5_retention');
B=dlmread('cost.csv',',');P=dlmread('choices.csv',',');f=canvas(2.43);
tit={'(a) Text loss (10^3)','(b) Field choice (%)','(c) Rules, SC (%)','(d) Classifier, SC (%)'};
for i=1:4
 ax=panel(i,.318,.547);hh=[];
 if i==1
  x=B(:,1);y=B(:,[3 2 4]);col=[1 4 2];labs={'Field','Span','Hindsight'};range=[0 16 100 320];ticks=0:4:16;yl=100:50:300;
 elseif i==2
  x=B(:,1);y=B(:,5:7);col=[2 3 4];labs={'0.25d','0.5d','1.0d'};range=[0 16 -5 105];ticks=0:4:16;yl=0:25:100;
 elseif i==3
  x=P(:,1);y=P(:,2:5);col=1:4;labs={'Field','Recheck','Gate','Span'};range=[.82 4.18 27 56];ticks=1:4;yl=30:5:55;
 else
  x=P(:,1);y=P(:,6:8);col=1:3;labs={'Field','Sentence','Gate'};range=[.82 4.18 27 56];ticks=1:4;yl=30:5:55;
 end
 for j=1:size(y,2)
  c=col(j);h=plot(x,y(:,j),'-','Color',C(c,:),'Marker',mk(c),'MarkerFaceColor',C(c,:),'MarkerEdgeColor',[.12 .12 .12],'MarkerSize',4,'LineWidth',.85);
  if i<3,set(h,'MarkerIndices',1+4*(j-1):25:length(x));end
  hh=[hh h];
 end
 axis(range);set(ax,'xtick',ticks,'ytick',yl,'FontSize',8);
 if i<3,xlabel('Miss weight w','FontSize',8.6);else,xlabel('Templates b','FontSize',8.6);end
 title(tit{i},'FontSize',9);
 for j=1:length(hh)
  k=mod(j-1,2);r=floor((j-1)/2);c=col(j);
  xx=.051+(i-1)*.246+.116*k;yy=.102-.063*r;
  annotation(f,'line',[xx xx+.021],[yy yy],'Color',C(c,:),'LineWidth',1.6);
  annotation(f,'textbox',[xx+.026 yy-.033 .096 .065],'String',labs{j},'FontName','Times New Roman','FontSize',7.65,'LineStyle','none','Margin',0,'VerticalAlignment','middle');
 end
end
publish(f,'fig7_sensitivity');
end
function f=canvas(ht)
f=figure('Visible','off','Color','w','Units','inches','Position',[.1 .1 7.23 ht],'PaperUnits','inches','PaperSize',[7.23 ht],'PaperPosition',[0 0 7.23 ht],'Renderer','painters');
end
function a=panel(i,b,h)
a=axes('Units','normalized','Position',[.064+(i-1)*.245 b .189 h],'FontSize',8,'Box','on','Layer','top','GridLineStyle',':','GridAlpha',.34,'LineWidth',.65,'TickDir','in');
hold on;grid on;box on
end
function publish(f,name)
print(f,[name '.pdf'],'-dpdf','-painters');savefig(f,[name '.fig'],'compact');close(f);
end

