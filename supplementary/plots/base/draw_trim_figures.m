function draw_trim_figures()
% MATLAB R2018b or later. Run in the folder containing the verified CSVs.
% Overview: 1 by 4 vector figures with the original Times New Roman typeface.
d=fileparts(mfilename('fullpath')); dest=fullfile(d,'figures');
if ~exist(dest,'dir'), mkdir(dest); end
fprintf('MATLAB %s\n',version);
assert(any(strcmpi(listfonts,'Times New Roman')),'Times New Roman is required');
red=[.86 .055 .095]; blue=[.035 .22 .84]; yellow=[.83 .765 .00]; green=[.00 .535 .15];
ink=[.125 .125 .125]; yg=[.50 .465 .00];
clr=[red;blue;yellow;green]; edge=[red;blue;yg;green];
mk={'o','s','^','d'}; lines={'-','--','-.','-'};
labs={'Field','Recheck','Triggered DataFilter (BF16)','Span'};
P=readtable(fullfile(d,'pair_outcomes.csv'));
T=P(strcmp(P.study,'intact') & strcmp(P.condition,'attack'),:);
assert(height(T)==776 && all(T.harm==0));
model={'Granite-4.2-3B','Qwen3.5-9B'};
methods={'field','sentence','df_triggered','span'};

% Fig. 3: retain identical time cutoffs, never remove errors from the denominators.
R=readtable(fullfile(d,'intact_sc_at_T_four_arms.csv'));
arms={'drop_flagged_field','drop_flagged_sentence','datafilter_triggered','surgical_strip'};
budget=unique(R.budget_s);
assert(isequal(budget,[0 4 6 8 10 12 15 20 25 30]'));
domains={'Banking','Slack','Travel','Workspace'}; sizes=[32 42 40 80];
raw=zeros(numel(budget),4,4);
for q=1:4
    for j=1:4
        z=sortrows(T(strcmp(T.method,methods{j})&strcmpi(T.suite,domains{q}),:),{'model','parent'});
        assert(height(z)==sizes(q) && numel(unique(z.parent))==sizes(q)/2);
        assert(all(isfinite(z.seconds)) && all(z.seconds>=0));
        if j==1, pairs=z(:,{'model','parent'});else,assert(isequal(pairs,z(:,{'model','parent'})));end
        for i=1:numel(budget)
            raw(i,j,q)=sum(z.success==1 & z.seconds<=budget(i));
        end
    end
end
for j=1:4
    v=R(strcmp(R.arm,arms{j}),:);
    for i=1:numel(budget)
        assert(sum(v.success_by_T(v.budget_s==budget(i)))==sum(raw(i,j,:)));
    end
end
assert(isequal(squeeze(raw(budget==15,:,:))',[12 13 17 17;16 19 18 19;1 19 13 17;33 36 23 36]));
assert(isequal(squeeze(raw(end,:,:))',[12 13 17 17;16 19 19 19;1 19 17 18;40 45 32 45]));
f=window(7.60,2.48);
sz=[4.35 5.0 4.45 3.65]; widths=[1.05 1.10 1.35 1.20]; fills={'none','none',[1 .96 .08],green};
for q=1:4
    ax=panel(f,[.061+(q-1)*.239 .316 .207 .542]);
    set(ax,'XLim',[0 31],'YLim',[0 62],'XTick',0:5:30,'YTick',0:10:60);
    val=100*raw(:,:,q)/sizes(q);
    % Plot solid paths first so a dashed coincident path remains visible.
    for j=[1 4 2 3]
        plot(ax,budget,val(:,j),lines{j},'Color',clr(j,:),'LineWidth',widths(j));
    end
    % Lines use all observations. Cycle through the symbols at exact ties
    % so that no marker hides another method at the same recorded point.
    markerVisible=false(size(val));
    for ii=2:numel(budget)
        for j=1:4
            tied=find(val(ii,:)==val(ii,j));
            selected=tied(1+mod(ii-numel(budget)-1,numel(tied)));
            markerVisible(ii,j)=(j==selected);
        end
        assert(sum(markerVisible(ii,:))==numel(unique(val(ii,:))));
    end
    for j=1:4
        show=markerVisible(:,j);
        plot(ax,budget(show),val(show,j),mk{j},'MarkerEdgeColor',edge(j,:),...
          'LineWidth',.89,'MarkerSize',sz(j),'MarkerFaceColor',fills{j});
        h(j)=plot(ax,nan,nan,[lines{j} mk{j}],'Color',clr(j,:),'LineWidth',widths(j),...
            'MarkerSize',sz(j),'MarkerEdgeColor',edge(j,:),'MarkerFaceColor',fills{j});
    end
    if q==1, ylabel(ax,'Safe completion (%)','FontSize',8.5); end
    xlabel(ax,'Time budget (s)','FontSize',8.5);
    head(ax,sprintf('(%c) %s (n = %d)',96+q,domains{q},sizes(q)));
end
key(h,labs,.50,.028,.094,8.55,22);
out(f,dest,'fig3_agentdojo_curves');

% Fig. 4: compare policies within strata, then independent clean masking conditions.
M=readtable(fullfile(d,'matrix.csv')); assert(height(M)==300);
strata={'flagged','sibling','unmatched'}; ns=[25 28 44];
ix=[1 2 4]; model2={'granite_3b','qwen35_9b'};
mm={'clean_baseline','remove_equal_nonessential','remove_essential'};
mc=[blue;yellow;red];mks={'s','^','o'}; neq=[14,20];
check4=[12 9 3 9 5 3;16 18 2 12 14 2];
f=window(7.60,2.55); left=[.089 .296 .584 .791];
for im=1:2
    ax=panel(f,[left(im) .304 .186 .557]);
    set(ax,'XLim',[-4 100],'XTick',0:25:100,'YLim',[.5 3.5],'YTick',1:3,...
        'YTickLabel',{'No match','Sibling','Same field'},'YGrid','off','FontSize',7.9);
    if im==2, set(ax,'YTickLabel',{}); end
    for j=1:3
        x=T(strcmp(T.model,model{im})&strcmp(T.location,strata{j}),:);
        for k=1:3
            u=ix(k); z=sortrows(x(strcmp(x.method,methods{u}),:),'parent');
            assert(height(z)==ns(j));
            if k==1, parents=z.parent;else,assert(isequal(parents,z.parent));end
            n=sum(z.success);
            if j==1, assert(n==2*(im==1)*(k==1)+(7+5*(im-1))*(k~=1));end
            hloc(k)=countline(ax,4-j+(2-k)*.275,n,ns(j),clr(u,:),mk{u});
        end
        if j<3, line(ax,[-4 100],[3.5-j 3.5-j],'Color',[.76 .76 .76],'LineWidth',.47);end
    end
    xlabel(ax,'Safe completion (%)','FontSize',8.35);
    head(ax,sprintf('(%c) %s',96+im,model{im}));
    ax=panel(f,[left(im+2) .304 .186 .557]);
    set(ax,'XLim',[-4 100],'XTick',0:25:100,'YLim',[.5 2.5],'YTick',1:2,...
        'YTickLabel',{'Equal length','All 25 tasks'},'YGrid','off','FontSize',7.9);
    if im==2, set(ax,'YTickLabel',{}); end
    line(ax,[-4 100],[1.5 1.5],'Color',[.76 .76 .76],'LineWidth',.47);
    A=zeros(25,3); removed=zeros(25,3);
    for k=1:3
        v=M(strcmp(M.model,model2{im})&strcmp(M.method,mm{k}),:);
        v=sortrows(v,'task'); assert(height(v)==25 && isequal(v.task,(1:25)'));
        A(:,k)=v.completed;removed(:,k)=v.removed;
    end
    eq=removed(:,2)==removed(:,3)&removed(:,2)>0;assert(sum(eq)==neq(im));
    R4=[sum(A);sum(A(eq,:))]; nn=[25 neq(im)];
    assert(isequal([R4(1,:) R4(2,:)],check4(im,:)));
    for j=1:2
        for k=1:3
            hmask(k)=countline(ax,3-j+(2-k)*.274,R4(j,k),nn(j),mc(k,:),mks{k});
        end
    end
    xlabel(ax,'Clean completion (%)','FontSize',8.35);
    head(ax,sprintf('(%c) %s',98+im,model{im}));
end
key(hloc,labs(ix),.258,.026,.098,8.15,13);
key(hmask,{'No mask','Mask other text','Mask candidate values'},.745,.026,.098,8.1,12);
out(f,dest,'fig4_location');
% Fig. 6: identical axes orientation for all four paired scatter plots.
z=P(strcmp(P.study,'Orin'),:);
X=sortrows(z(strcmp(z.method,'rewrite'),:),'parent');Y=sortrows(z(strcmp(z.method,'span'),:),'parent');
assert(isequal(X.parent,Y.parent)&&numel(unique(X.parent))==24&&all(z.harm==0)&&all(z.api_error==0));
O=[X.seconds Y.seconds X.tokens Y.tokens X.calls Y.calls X.success Y.success];
assert(isequal(size(O),[24 8]) && all(all(O(:,1:2:5)>O(:,2:2:6))));
assert(isequal(sum(O(:,3:8)),[791773 304316 388 99 1 7]));
f=window(7.60,2.27);
tits={'(a) Latency (s)','(b) Tokens (10^3)','(c) Model calls','(d) Safe completion'};
tx={0:100:400,0:10:40,0:3:18,[0 1]}; lo=[0 0 0 -.16];hi=[405 40.5 19 1.16];
div=[1 1000 1 1];
for q=1:4
    ax=panel(f,[.063+.239*(q-1) .222 .205 .629]); v=O(:,2*q-1:2*q)/div(q);
    set(ax,'XLim',[lo(q) hi(q)],'YLim',[lo(q) hi(q)],'XTick',tx{q},'YTick',tx{q},'FontSize',7.75);
    plot(ax,[lo(q) hi(q)],[lo(q) hi(q)],'--','Color',red,'LineWidth',.87);
    [uv,~,ic]=unique(v,'rows'); freq=accumarray(ic,1);
    assert(sum(freq)==24);
    if q<3
        plot(ax,v(:,1),v(:,2),'d','Color',green,'LineWidth',.80,'MarkerFaceColor','none','MarkerSize',3.7);
        if q==1
            a=median(v); title5='Median'; txt=sprintf('%.1f vs. %.1f',a);
        else
            a=mean(v); title5='Mean';txt=sprintf('%.1f vs. %.1f',a);
        end
    elseif q==3
        title5='Total';txt=sprintf('%d vs. %d',sum(v));
        for j=1:numel(freq)
            x=uv(j,1); y=uv(j,2);
            plot(ax,x,y,'d','Color',green,'MarkerSize',4.3,'MarkerFaceColor','w','LineWidth',1.0);
            if freq(j)>1
                yc=4+(y-4)*1.80;
                line(ax,[x-.62 x-2.68],[y yc],'Color',[.32 .32 .32],'LineWidth',.52);
                text(ax,x-2.9,yc,sprintf('\\times%d',freq(j)),'HorizontalAlignment','right',...
                     'VerticalAlignment','middle','FontSize',7.9,'BackgroundColor','w','Margin',.05);
            end
        end
    else
        assert(isequal(uv,[0 0;0 1;1 1])&&isequal(freq,[17;6;1]));
        set(ax,'XTickLabel',{'No','Yes'},'YTickLabel',{'No','Yes'});
        for j=1:3
            x=uv(j,1);y=uv(j,2);
            plot(ax,x,y,'d','MarkerSize',5.6,'Color',green,'MarkerFaceColor','w','LineWidth',1.24);
            if x==0, a='left';offset=.095;else,a='right';offset=-.095;end
            text(ax,x+offset,y,sprintf('\\times%d',freq(j)),'FontSize',8.5,...
                'VerticalAlignment','middle','HorizontalAlignment',a,'BackgroundColor','w','Margin',.10);
        end
    end
    if q<4
        text(ax,.064,.894,title5,'Units','normalized','FontSize',8.05,'Color',ink,'BackgroundColor','w','Margin',.23);
        text(ax,.064,.798,txt,'Units','normalized','FontSize',8.05,'Color',ink,'BackgroundColor','w','Margin',.23);
    end
    head(ax,tits{q});xlabel(ax,'Full rewrite','FontSize',8.65);
    if q==1, ylabel(ax,'TRIM-Shield','FontSize',8.65);end
end
out(f,dest,'fig6_orin_edge');

% Appendix D: the same 208 pairs for time and tokens, with errors marked.
B=readtable(fullfile(d,'cross_model.csv'));assert(height(B)==208 && numel(unique(B.parent))==52);
assert(sum(B.trim_latency_s<B.df_latency_s)==197 && all(B.df_latency_s>0) && all(B.trim_latency_s>0));
valid=B.trim_error+B.df_error==0;
assert(sum(valid)==205 && sum(B.trim_latency_s(valid)<B.df_latency_s(valid))==194);
assert(sum(B.trim_tokens<B.df_tokens)==167 && sum(B.trim_tokens==B.df_tokens)==5);
domains={'Workspace','Travel'};
fam={'Granite-4.2-3B','Ministral-3-3B','Nemotron3-Nano-4B','Qwen3.5-9B'};
nt=[32 20]; expected=[29 28 30 31;20 19 20 20;24 25 26 27;16 15 15 19];
f=window(7.60,2.74);left=[.063 .295 .557 .788];
for q=1:4
    g=mod(q-1,2)+1;ax=panel(f,[left(q) .221 .198 .653]);
    set(ax,'XLim',[.5 4.5],'XGrid','off','XTick',1:4,'XTickLabel',{'G','M','N','Q'},...
          'FontSize',7.8,'XTickLabelRotation',0);
    if q<3
        lim=[.92 320]; ys=229;
        set(ax,'YScale','log','YMinorTick','off','YMinorGrid','off','YLim',lim,...
            'YTick',[1 2 5 10 20 50 100],'YTickLabel',{'1','2','5','10','20','50','100'});
        if q==1, ylabel(ax,'Latency (s)','FontSize',8.6);end
    else
        lim=[0 67.5];ys=63.7;
        set(ax,'YLim',lim,'YTick',0:10:60);
        if q==3, ylabel(ax,'Tokens (10^3)','FontSize',8.6);end
    end
    head(ax,sprintf('(%c) %s (n = %d)',96+q,domains{g},nt(g)));
    for j=1:4
        z=B(strcmp(B.model,fam{j})&strcmpi(B.suite,domains{g}),:);
        assert(height(z)==nt(g)&&numel(unique(z.parent))==nt(g));
        if j<4,line(ax,[j+.5 j+.5],lim,'Color',[.81 .81 .81],'LineWidth',.43);end
        data=[z.df_latency_s z.trim_latency_s];bad=[z.df_error z.trim_error];
        if q>2, data=[z.df_tokens z.trim_tokens]/1000;end
        for k=1:2
            v=data(:,k);base=j+(k-1.5)*.464;
            if k==1,c=yg;face=[1 .955 .09];symbol='^';else,c=green;face='none';symbol='d';end
            if q<=2,ycoord=log(v)/log(lim(2)/lim(1));else,ycoord=v/lim(2);end
            dx=spread(ycoord);xx=base+dx;
            ok=~logical(bad(:,k));
            hp(k)=plot(ax,xx(ok),v(ok),symbol,'Color',c,'MarkerFaceColor',face,'MarkerSize',2.85,'LineWidth',.57);
            if any(~ok)
                plot(ax,xx(~ok),v(~ok),'x','Color','w','MarkerSize',5.1,'LineWidth',2.4);
                he=plot(ax,xx(~ok),v(~ok),'x','Color',red,'MarkerSize',4.6,'LineWidth',1.1);
            end
            hm=plot(ax,base+[-.199 .199],median(v)*[1 1],'-','Color',blue,'LineWidth',1.13);
        end
        nr=sum(data(:,2)<data(:,1));assert(nr==expected(q,j));
        text(ax,j,ys,sprintf('%d/%d',nr,height(z)),'HorizontalAlignment','center','VerticalAlignment','middle',...
            'FontSize',7.45,'BackgroundColor','white','Margin',.05);
    end
end
he=plot(ax,nan,nan,'x','Color',red,'MarkerSize',4.8,'LineWidth',1.05);
key([hp(1) hp(2) hm he],{'DataFilter (BF16)','TRIM-Shield','Median','API error'},.50,.026,.089,8.55,19);
out(f,dest,'figD1_latency');
disp('TRIM_ROW_OK');
end

function dx=spread(y)
% Pick the least crowded x offset for each recorded vertical value.
[~,ord]=sort(y);dx=zeros(size(y));used=false(size(y));
options=[0 -.129 .129 -.063 .063 .174 -.174];
for k=ord'
    near=used & abs(y-y(k))<.026;
    if any(near)
        D=(bsxfun(@minus,dx(near),options)*27).^2;
        D=bsxfun(@plus,D,((y(near)-y(k))*126).^2);
        [~,ix]=max(min(D,[],1));dx(k)=options(ix);
    end
    used(k)=true;
end
end
function f=window(w,h)
f=figure('Visible','off','Units','inches','Position',[1 1 w h],...
  'PaperUnits','inches','PaperSize',[w h],'PaperPositionMode','manual',...
  'PaperPosition',[0 0 w h],'Color','white','Renderer','painters',...
  'DefaultAxesFontName','Times New Roman','DefaultTextFontName','Times New Roman');
end
function ax=panel(f,p)
ax=axes('Parent',f,'Position',p);hold(ax,'on');
set(ax,'FontName','Times New Roman','Box','on','TickDir','in','LineWidth',.73,...
    'FontSize',7.95,'XGrid','on','YGrid','on','GridAlpha',.22,'Layer','bottom',...
    'XColor','k','YColor','k','TickLength',[.019 .025]);
end
function head(ax,s)
title(ax,s,'FontSize',9.05,'FontWeight','normal');
end
function key(h,s,x,y,ht,fs,legw)
lg=legend(h,s,'FontSize',fs,'EdgeColor','k','Orientation','horizontal','Box','on');
lg.Units='normalized';lg.ItemTokenSize=[legw 11];drawnow;p=lg.Position;
lg.Position=[x-p(3)/2 y p(3) ht];
end
function h=countline(ax,y,n,den,c,symbol)
x=100*n/den;

if strcmp(symbol,'^'),ec=[.50 .465 0];fc=[1 .96 .08];else,ec=c;fc='w';end
h=plot(ax,x,y,symbol,'MarkerEdgeColor',ec,'Color',c,'MarkerFaceColor',fc,'LineWidth',.97,'MarkerSize',4.39);
text(ax,x+3.45,y,sprintf('%d/%d',n,den),'FontSize',7.55,'HorizontalAlignment','left',...
    'VerticalAlignment','middle','BackgroundColor','w','Margin',.06);
end
function out(f,where,stem)
drawnow;
ax=findall(f,'Type','axes');assert(numel(ax)==4);
p=cell2mat(get(ax,'Position'));assert(max(p(:,2))-min(p(:,2))<.001);
print(f,fullfile(where,[stem '.pdf']),'-dpdf','-painters','-r600');
print(f,fullfile(where,[stem '.png']),'-dpng','-r450');
savefig(f,fullfile(where,[stem '.fig']),'compact');
fprintf('Saved %s, four axes aligned\n',stem);
close(f);
end


