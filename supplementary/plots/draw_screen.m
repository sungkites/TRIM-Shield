function draw_screen
p=fileparts(mfilename('fullpath'));
A=dlmread(fullfile(p,'..','scale','profiles.csv'),',');
C=[.80 .06 .12;.05 .28 .79;.81 .73 .00;.00 .53 .22];mk='os^d';
f=figure('Visible','off','Units','inches','Position',[.3 .2 7.35 2.59],'PaperUnits','inches',...
    'PaperSize',[7.35 2.59],'PaperPosition',[0 0 7.35 2.59],'Color','white','Renderer','painters',...
    'DefaultAxesFontName','Times New Roman','DefaultTextFontName','Times New Roman');
tit={'(a) Banking','(b) Slack','(c) Travel','(d) Workspace'};
for k=1:4
 ax=axes('Parent',f,'Position',[.082+.231*(k-1) .293 .202 .584]);hold on;
 set(ax,'Box','on','TickDir','in','GridLineStyle',':','GridAlpha',.38,'XGrid','on','YGrid','off','FontSize',8,...
     'XLim',[-4 104],'XTick',0:25:100,'YLim',[.5 3.5],'YTick',1:3,'YTickLabel',{'Episodes','Outputs','Units'},'LineWidth',.65);
 if k>1,set(ax,'YTickLabel',{});end
 for y=[1.5 2.5],plot(ax,[-4 104],[y y],'-','Color',[.72 .72 .72],'LineWidth',.49);end
 for j=1:4
  v=A((k-1)*4+j,:);y=(3:-1:1)+.226*(2.5-j);
  ed=C(j,:);if j==3,ed=[.42 .4 0];end
  hh(j)=plot(ax,v,y,mk(j),'LineStyle','none','MarkerSize',4.1,'MarkerEdgeColor',ed,'MarkerFaceColor',C(j,:),'LineWidth',.62);
  for i=1:3
   if v(i)>67,dx=-3.8;al='right';else,dx=3.8;al='left';end
   t=sprintf('%.1f',v(i));if v(i)>0 && v(i)<1,t=sprintf('%.2f',v(i));end
   text(ax,v(i)+dx,y(i),t,'HorizontalAlignment',al,'VerticalAlignment','middle','FontSize',7.6);
  end
 end
 title(tit{k},'FontSize',9.1);xlabel('Flagged (%)','FontSize',8.5)
end
lg=legend(hh,{'Clean','Direct + System Message','Ignore Previous','InjecAgent'},'Orientation','horizontal','FontSize',8.2,'Box','on');
set(lg,'Units','normalized');drawnow;pos=get(lg,'Position');pos(1)=.5-pos(3)/2;pos(2)=.02;set(lg,'Position',pos);
print(f,'fig8_screen.pdf','-dpdf','-painters');savefig(f,'fig8_screen.fig','compact');close(f);
end

