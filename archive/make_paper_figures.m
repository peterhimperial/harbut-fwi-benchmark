function make_paper_figures(out)
% Generate the seven paper figures and tables from saved reconstructions only.
% From the benchmark root: addpath('scripts'); make_paper_figures('/path/out')
% A copy in the paper bundle uses the compact figure_inputs.mat beside it.
arguments
    out (1,:) char
end
here = fileparts(mfilename('fullpath'));
portable = fullfile(here,'figure_inputs.mat');
if isfile(portable)
    P = load(portable);
else
    root = fileparts(here);
    work = tempname;
    mkdir(work);
    cleanup = onCleanup(@() rmdir(work,'s'));
    new = fullfile(root,'data','processed','harbut_per_path');
    frozen = fullfile(root,'data','paper_results');
    baseW = unpack(fullfile(frozen,'width_sweep.npz'),work);
    baseD = unpack(fullfile(frozen,'depth_sweep.npz'),work);
    P.before_after = readtable(fullfile(new,'sweep_before_after.csv'));
    widths = read_npy(baseW,'widths_mm');
    depths = read_npy(baseD,'depths_mm');
    assert(isequal(widths,[30;40;50;60;70;80;100;120]) && isequal(depths,[2;4;6]));
    assert(height(P.before_after)==10 && isequal(P.before_after.width_mm(1:8),widths));
    P.W = sweep_data(baseW,P.before_after(1:8,:),new,work);
    P.D = sweep_data(baseD,P.before_after([9 6 10],:),new,work);
    assert(isequal(P.D.metrics.depth_mm,depths));
    P.W.ratio = read_npy(baseW,'widths_over_lambda');
    timing_file = fullfile(frozen,'hann_historical_timings.csv');
    P.hann_times = readtable(timing_file);
    if ismember('host',P.hann_times.Properties.VariableNames)
        P.hann_times = removevars(P.hann_times,'host');
    end
    P.hann_times.workstation = repmat("A",height(P.hann_times),1);
    P.E = echo_data(root,work);
end
check_values(P);
if ~isfolder(out), mkdir(out); end
save(fullfile(out,'figure_inputs.mat'),'-struct','P','-v7');
write_tables(P,out);
style = paper_defaults();
fig_width_profiles(P.W,out);
summary_plot(P.W,P.W.ratio,'Hann width, W/L_{60}',out,'fig02_width_summary',[0 105],[],[0.5 4],[0.02 0.08]);
fig_depth_profiles(P.D,out);
summary_plot(P.D,P.D.metrics.depth_mm,'True wall-loss depth, D (mm)',out,'fig04_depth_summary',[65 105],[2 4 6],[2 6],[0.02 0.08]);
fig_echo_maps(P.E,out);
fig_echo_profile(P.E,out);
fig_runtime(P.hann_times,P.E,out);
end

function E=echo_data(root,work)
e=fullfile(root,'data','processed','echo');
h=unpack(fullfile(e,'harbut60','w200_d5_harbut60.npz'),work);
f=unpack(fullfile(e,'fwi_lbfgs','w200_d4_fwi_lbfgs.npz'),work);
truth=load(fullfile(root,'data','pogo','echo','full','a0_50k_echo_full_truth.mat'),'x','y','thickness_m');
H=read_npy(h,'thickness_stages');
F=read_npy(f,'thickness');
maps={truth.thickness_m,squeeze(H(end,:,:)),squeeze(F(end,:,:))};
xs={truth.x,read_npy(h,'gx'),read_npy(f,'gx')};
ys={truth.y,read_npy(h,'gy'),read_npy(f,'gy')};
axis=(-300:300)'*1e-3;
[X,Y]=ndgrid(axis,axis);
fields=cell(1,3); I=cell(1,3);
for j=1:3
    I{j}=griddedInterpolant({xs{j}(:),ys{j}(:)},maps{j},'linear','none');
    fields{j}=reshape(I{j}(X(:),Y(:)),size(X));
end
foot=fields{1}<0.00975;
[dx,dy]=ndgrid(-10:10,-10:10);
dilated=conv2(double(foot),double(dx.^2+dy.^2<=100),'same')>0;
[min_t,k]=min(truth.thickness_m,[],'all','linear');
[ix,iy]=ind2sub(size(truth.thickness_m),k);
pt=[truth.x(ix),truth.y(iy)];
assert(isequal(round(pt*1000),[-21 57]) && round(1000*(0.01-min_t),3)==5);
[vec,val]=eig(cov([X(foot),Y(foot)]));
[~,i]=max(diag(val));
direction=vec(:,i).';
% Preserve the signed orientation in the original plotted profile.
if direction(1)>0, direction=-direction; end
assert(abs(mod(atan2d(direction(2),direction(1)),180)-172.0686)<0.001);
offset=linspace(-0.14,0.14,561)';
line=pt+offset*direction;
E.offset_mm=1000*offset;
E.profile_mm=zeros(numel(offset),3);
E.thickness_mm=cell(1,3);
crop=abs(axis)<=0.14;
E.map_axis_mm=axis(crop)*1000;
E.deepest_point_mm=pt*1000;
E.profile_direction=direction;
M=zeros(3,6);
hm=read_npy(h,'rmse_history'); fm=read_npy(f,'rmse_mm');
rmse=[0,1000*hm(end),fm(end)];
for j=1:3
    E.profile_mm(:,j)=1000*I{j}(line);
    E.thickness_mm{j}=1000*fields{j}(crop,crop);
    loss=1000*(0.01-fields{j});
    M(j,:)=[1000*(0.01-I{j}(pt)),max(loss(dilated)), ...
        nnz(dilated & loss>1),nnz(dilated & loss>2),nnz(dilated & loss>3),rmse(j)];
end
E.metrics=array2table(M,'VariableNames',{'loss_at_true_deepest_mm','maximum_footprint_loss_mm', ...
    'area_over_1mm_mm2','area_over_2mm_mm2','area_over_3mm_mm2','whole_field_rmse_mm'});
E.metrics=addvars(E.metrics,["True";"HARBUT";"FWI"],'Before',1,'NewVariableNames','method');
E.diffraction_s=sum(read_npy(h,'harbut_wall_time_history_s'));
E.tft_s=read_npy(h,'tft_wall_time_s');
E.fwi_stage_s=read_npy(f,'stage_wall_time_s');
E.fwi_s=sum(E.fwi_stage_s);
E.ratio=E.fwi_s/(E.diffraction_s+E.tft_s);
E.error_limit=max(cellfun(@(a)max(abs(a-E.thickness_mm{1}),[],'all'),E.thickness_mm(2:3)));
end

function check_values(P)
w=P.W.metrics; d=P.D.metrics; E=P.E;
pairs=[w.harbut_recovery_pct,w.fwi_recovery_pct];
check(round(pairs([1 6 8],:),1),[23.2 22.8;79.5 74.9;89.3 90.3],'width recovery');
check(round([d.harbut_recovery_pct,d.fwi_recovery_pct],1),[81.6 74.5;79.5 74.9;75.4 76.7],'depth recovery');
check(round([min(d.harbut_rmse_mm),max(d.harbut_rmse_mm);min(d.fwi_rmse_mm),max(d.fwi_rmse_mm)],3), ...
    [0.045 0.071;0.022 0.052],'depth RMSE ranges');
check(round(E.metrics{:,2:7},3),[5 5 15499 9337 1831 0; ...
    2.961 3.330 15369 8491 786 0.134;2.834 3.350 15348 8242 839 0.130],'Echo metrics');
r=P.hann_times.fwi_over_tft_plus_harbut(P.hann_times.depth_mm==4);
check(round([min(r),max(r),E.ratio]),[642 952 1547],'timing ratios');
check(round([E.diffraction_s,E.diffraction_s+E.tft_s,E.fwi_s/60],2),[9.98 22.20 572.25],'Echo runtime');
fprintf('Width recovery HARBUT/FWI (30, 80, 120 mm): %.1f/%.1f, %.1f/%.1f, %.1f/%.1f %%\n',pairs([1 6 8],:).');
fprintf('Depth recovery HARBUT/FWI (2, 4, 6 mm): %.1f/%.1f, %.1f/%.1f, %.1f/%.1f %%\n',[d.harbut_recovery_pct,d.fwi_recovery_pct].');
fprintf('Depth RMSE ranges (mm): %.3f–%.3f and %.3f–%.3f\n',min(d.harbut_rmse_mm),max(d.harbut_rmse_mm),min(d.fwi_rmse_mm),max(d.fwi_rmse_mm));
disp(E.metrics);
fprintf('Runtime ratios: width %.0f–%.0f; Echo %.0f. Echo: %.2f s, %.2f s, %.2f min.\n',min(r),max(r),E.ratio,E.diffraction_s,E.diffraction_s+E.tft_s,E.fwi_s/60);
end

function check(actual,expected,what)
assert(isequal(actual,expected),'Value check failed for %s. Actual: %s; expected: %s',what,mat2str(actual),mat2str(expected));
end

function write_tables(P,out)
writetable([P.W.metrics;P.D.metrics([1 3],:)],fullfile(out,'sweep_accuracy.csv'));
profiles=cell(10,1);
for i=1:8, profiles{i}=profile_table(P.W,i); end
profiles{9}=profile_table(P.D,1);
profiles{10}=profile_table(P.D,3);
writetable(vertcat(profiles{:}),fullfile(out,'sweep_profiles.csv'));
writetable(P.before_after,fullfile(out,'sweep_before_after.csv'));
writetable(P.hann_times,fullfile(out,'hann_historical_timings.csv'));
writetable(P.E.metrics,fullfile(out,'echo_metrics.csv'));
profile=array2table([P.E.offset_mm,P.E.profile_mm], ...
    'VariableNames',{'distance_mm','true_mm','harbut_mm','fwi_mm'});
writetable(profile,fullfile(out,'echo_profile.csv'));
E=P.E;
timing=table("B",E.diffraction_s,E.tft_s,E.fwi_stage_s(1),E.fwi_stage_s(2),E.fwi_s,E.ratio, ...
    'VariableNames',{'workstation','harbut_diffraction_s','harbut_tft_s','fwi_35khz_s','fwi_60khz_s','fwi_inversion_s','fwi_over_tft_plus_harbut'});
writetable(timing,fullfile(out,'echo_timings.csv'));
end

function S=sweep_data(base,rows,new,work)
S.metrics=rows(:,{'width_mm','depth_mm'});
S.metrics.harbut_centre_mm=rows.centre_thickness_after_mm;
S.metrics.fwi_centre_mm=1000*read_npy(base,'fwi_centre_thickness_m');
S.metrics.harbut_recovery_pct=rows.depth_recovery_after_pct;
S.metrics.fwi_recovery_pct=100*read_npy(base,'fwi_recovered_depth_fraction');
S.metrics.harbut_rmse_mm=rows.rmse_after_mm;
S.metrics.fwi_rmse_mm=1000*read_npy(base,'fwi_rmse_m');
S.tx=1000*read_npy(base,'true_profile_x_m');
S.fx=1000*read_npy(base,'fwi_profile_x_m');
S.true=1000*read_npy(base,'true_profile_m');
S.fwi=1000*read_npy(base,'fwi_profile_m');
assert(max(abs(rows.rmse_before_mm-1000*read_npy(base,'harbut_rmse_m'))) < 1e-10);
for i=1:height(rows)
    w=rows.width_mm(i); d=rows.depth_mm(i);
    sub='width';
    if d~=4, sub=sprintf('depth_%d',d); end
    b=unpack(fullfile(new,sub,sprintf('w%03d_d%d_harbut60.npz',w,d)),work);
    assert(abs(read_npy(b,'defect_depth_m')-d*1e-3)<1e-12);
    assert(abs(read_npy(b,'width_m')-w*1e-3)<1e-12);
    a=read_npy(b,'thickness_stages');
    assert(size(a,1)==8 && all(isfinite(a),'all'));
    gx=read_npy(b,'gx'); gy=read_npy(b,'gy');
    [~,ix]=min(abs(gx)); [~,iy]=min(abs(gy));
    assert(abs(1000*a(end,ix,iy)-rows.centre_thickness_after_mm(i))<1e-9);
    rmse=read_npy(b,'rmse_history');
    assert(abs(1000*rmse(end)-rows.rmse_after_mm(i))<1e-9);
    assert(isfile(fullfile(b,'calibration_factor.npy')));
    keep=abs(gx)<=0.15;
    S.hx=1000*gx(keep);
    S.h(i,:)=1000*reshape(a(end,keep,iy),1,[]);
    rmdir(b,'s');
end
end
function t=profile_table(S,i)
mesh_x=[S.tx(:); S.hx(:); S.fx(:)];
method=[repmat("True",numel(S.tx),1); repmat("HARBUT",numel(S.hx),1); repmat("FWI",numel(S.fx),1)];
thickness_mm=[S.true(i,:)'; S.h(i,:)'; S.fwi(i,:)'];
n=numel(mesh_x);
t=table(repmat(S.metrics.width_mm(i),n,1),repmat(S.metrics.depth_mm(i),n,1),method,mesh_x,thickness_mm, ...
    'VariableNames',{'width_mm','depth_mm','method','x_mm','thickness_mm'});
end
function folder=unpack(filename,work)
folder=tempname(work); mkdir(folder); unzip(filename,folder);
end
function a=read_npy(folder,key)
filename=fullfile(folder,[key '.npy']);
fid=fopen(filename,'rb','ieee-le');
assert(fid>=0,'Missing %s',filename);
closer=onCleanup(@() fclose(fid));
magic=fread(fid,8,'uint8').';
assert(isequal(magic,[147 double('NUMPY') 1 0]),'Unexpected NPY header in %s',filename);
len=fread(fid,1,'uint16');
head=char(fread(fid,len,'uint8').');
assert(contains(head,'<f8') && contains(head,'False'),'Unexpected NPY format in %s',filename);
shape=regexp(head,'shape.{0,5}\(([^)]*)\)','tokens','once');
dims=str2double(regexp(shape{1},'\d+','match'));
a=fread(fid,prod(dims),'double=>double');
if numel(dims)>1
    a=permute(reshape(a,fliplr(dims)),numel(dims):-1:1);
end
end

function fig_width_profiles(S,out)
fig=new_figure(9.5);
layout=tiledlayout(fig,2,4,'TileSpacing','compact','Padding','compact');
for i=1:8
    ax=nexttile(layout);
    profile_lines(ax,S.tx,S.true(i,:),S.hx,S.h(i,:),S.fx,S.fwi(i,:),':');
    xlim(ax,[-150 150]); ylim(ax,[5.5 10.15]); grid(ax,'on');
    text(ax,0.96,0.04,sprintf('%d mm\n%.2f L_{60}',S.metrics.width_mm(i),S.ratio(i)), ...
        'Units','normalized','HorizontalAlignment','right','VerticalAlignment','bottom','FontSize',8);
    panel(ax,char(96+i));
    if i==1
        key=legend(ax,'Box','off','Orientation','horizontal');
        key.Layout.Tile='south';
    end
end
xlabel(layout,'x (mm)','FontSize',9);
ylabel(layout,'Remaining thickness (mm)','FontSize',9);
save_plot(fig,out,'fig01_width_profiles');
end

function fig_depth_profiles(S,out)
fig=new_figure(8.5);
layout=tiledlayout(fig,1,1,'Padding','compact');
ax=nexttile(layout);
for i=1:3
    h=profile_lines(ax,S.tx,S.true(i,:),S.hx,S.h(i,:),S.fx,S.fwi(i,:),':');
    text(ax,60,10-S.metrics.depth_mm(i),sprintf('D = %d mm',S.metrics.depth_mm(i)), ...
        'VerticalAlignment','middle');
    if i==1, profile_legend(ax,h,'south'); end
end
xlim(ax,[-150 150]); ylim(ax,[3.5 10.2]); grid(ax,'on');
xlabel(ax,'Position, x (mm)'); ylabel(ax,'Remaining thickness (mm)');
save_plot(fig,out,'fig03_depth_profiles');
end

function handles=profile_lines(ax,tx,t,hx,h,fx,f,true_style)
hold(ax,'on');
C=colours();
handles(1)=plot(ax,tx,t,true_style,'Color','k','LineWidth',1.2,'DisplayName','True');
handles(2)=plot(ax,hx,h,'-','Color',C(1,:),'LineWidth',1.2,'DisplayName','HARBUT');
handles(3)=plot(ax,fx,f,'--','Color',C(2,:),'LineWidth',1.2,'DisplayName','FWI');
end

function profile_legend(ax,handles,location)
key=legend(ax,handles,'Box','off','Orientation','horizontal','AutoUpdate','off');
key.Layout.Tile=location;
end

function summary_plot(S,x,caption,out,stem,bounds,ticks,x_range,rmse_range)
fig=new_figure(10.7);
layout=tiledlayout(fig,2,1,'TileSpacing','compact','Padding','compact');
ax=nexttile(layout);
handles=summary_lines(ax,x,S.metrics.harbut_recovery_pct,S.metrics.fwi_recovery_pct);
yline(ax,100,':','HandleVisibility','off');
ylim(ax,bounds); xlim(ax,x_range);
ylabel(ax,'Recovered wall-loss depth (%)');
profile_legend(ax,handles,'north');
if ~isempty(ticks), xticks(ax,ticks); end
panel(ax,'a');
ax=nexttile(layout);
summary_lines(ax,x,S.metrics.harbut_rmse_mm,S.metrics.fwi_rmse_mm);
xlim(ax,x_range); ylim(ax,rmse_range);
xlabel(ax,caption); ylabel(ax,'Thickness RMSE (mm)');
if ~isempty(ticks), xticks(ax,ticks); end
panel(ax,'b');
save_plot(fig,out,stem);
end

function handles=summary_lines(ax,x,h,f)
hold(ax,'on'); grid(ax,'on');
C=colours();
handles(1)=plot(ax,x,h,'-o','Color',C(1,:),'LineWidth',1,'MarkerSize',4,'DisplayName','HARBUT');
handles(2)=plot(ax,x,f,'-s','Color',C(2,:),'LineWidth',1,'MarkerSize',4,'DisplayName','FWI');
end

function fig_echo_maps(E,out)
fig=new_figure(8.7);
layout=tiledlayout(fig,2,6,'TileSpacing','compact','Padding','compact');
starts=[1 3 5 8 10];
titles={'True','HARBUT','FWI','HARBUT error','FWI error'};
fields=[E.thickness_mm,{E.thickness_mm{2}-E.thickness_mm{1},E.thickness_mm{3}-E.thickness_mm{1}}];
redblue=[5 48 97; 33 102 172; 67 147 195; 146 197 222; 209 229 240; ...
    247 247 247; 253 219 199; 244 165 130; 214 96 77; 178 24 43; 103 0 31]/255;
redblue=interp1(linspace(0,1,11),redblue,linspace(0,1,256));
for j=1:5
    ax=nexttile(layout,starts(j),[1 2]);
    imagesc(ax,E.map_axis_mm,E.map_axis_mm,fields{j}.');
    axis(ax,'xy','image'); xlim(ax,[-140 140]); ylim(ax,[-140 140]);
    xticks(ax,[-100 0 100]); yticks(ax,[-100 0 100]); xtickangle(ax,0);
    title(ax,titles{j}); xlabel(ax,'x (mm)'); ylabel(ax,'y (mm)');
    if j<=3
        colormap(ax,paper_viridis()); clim(ax,[5,10]);
    else
        colormap(ax,redblue); clim(ax,[-1,1]*E.error_limit);
    end
    cb=colorbar(ax); cb.Label.String='mm'; cb.Label.FontSize=9;
    grid(ax,'on');
    panel(ax,char(96+j));
end
save_plot(fig,out,'fig05_echo_maps');
end

function fig_echo_profile(E,out)
fig=new_figure(8.5);
layout=tiledlayout(fig,1,1,'Padding','compact');
ax=nexttile(layout);
x=E.offset_mm;
handles=profile_lines(ax,x,E.profile_mm(:,1),x,E.profile_mm(:,2),x,E.profile_mm(:,3),'-');
xlim(ax,[-154,154]); ylim(ax,[4.75,10.25]);
xlabel(ax,'Distance from true deepest point (mm)');
ylabel(ax,'Remaining thickness (mm)');
profile_legend(ax,handles,'south');
save_plot(fig,out,'fig06_echo_profile');
end

function fig_runtime(T,E,out)
fig=new_figure(8.5);
layout=tiledlayout(fig,1,2,'TileSpacing','compact','Padding','loose');
C=colours();
marks={'o','s','^'};
names={'Iterative HARBUT','TFT + HARBUT','FWI'};
w=T(T.depth_mm==4,:);
assert(isequal(w.width_mm,[30;40;50;60;70;80;100;120]));
h=w.harbut_diffraction_s;
y=[h,h+w.harbut_tft_s,w.fwi_inversion_s];
ax=nexttile(layout);
hold(ax,'on'); ax.YScale='log';
for j=1:3
    handles(j)=plot(ax,1:8,y(:,j),['-' marks{j}],'Color',C(j,:),'LineWidth',1, ...
        'MarkerSize',4,'DisplayName',names{j});
end
xticks(ax,1:8); xticklabels(ax,string(w.width_mm)); xtickangle(ax,0);
xlabel(ax,'Hann width, W (mm) [workstation A]'); ylabel(ax,'Wall-clock time (s)');
ylim(ax,[3 6e4]); xlim(ax,[0.55 8.45]); grid(ax,'on');
profile_legend(ax,handles,'north');
panel(ax,'a');

ax=nexttile(layout);
hold(ax,'on'); ax.YScale='log';
e=[E.diffraction_s,E.diffraction_s+E.tft_s,E.fwi_s];
for j=1:3
    plot(ax,j,e(j),marks{j},'Color',C(j,:),'LineWidth',1,'MarkerSize',4);
end
text(ax,1,e(1)*1.3,sprintf('%.2f s',e(1)),'HorizontalAlignment','center','VerticalAlignment','bottom');
text(ax,2,e(2)*1.3,sprintf('%.2f s',e(2)),'HorizontalAlignment','center','VerticalAlignment','bottom');
text(ax,3,e(3)/1.5,sprintf('%.1f min',e(3)/60),'HorizontalAlignment','center');
xticks(ax,1:3); xticklabels(ax,{'HARBUT','TFT + HARBUT','FWI'}); xtickangle(ax,0);
xlabel(ax,'Echo reconstruction [workstation B]');
ylim(ax,[3 6e4]); xlim(ax,[0.45 3.55]); ax.YGrid='on';
text(ax,0.98,0.04,sprintf('FWI / (TFT + HARBUT) = %.0f×',E.ratio), ...
    'Units','normalized','HorizontalAlignment','right','VerticalAlignment','bottom');
panel(ax,'b');
save_plot(fig,out,'fig07_runtime');
end

function c=colours()
c=[31 119 180; 255 127 14; 44 160 44]/255;
end

function panel(ax,letter)
text(ax,0.02,0.885,['(' letter ')'],'Units','normalized', ...
    'VerticalAlignment','top','FontWeight','bold');
end

function cleanup=paper_defaults()
settings={ ...
    'DefaultAxesFontName','Helvetica'; 'DefaultAxesFontSize',8; ...
    'DefaultAxesLabelFontSizeMultiplier',9/8; 'DefaultAxesTitleFontSizeMultiplier',9/8; ...
    'DefaultTextFontName','Helvetica'; 'DefaultTextFontSize',9; ...
    'DefaultLegendFontName','Helvetica'; 'DefaultLegendFontSize',8; ...
    'DefaultColorbarFontName','Helvetica'; 'DefaultColorbarFontSize',8; ...
    'DefaultAxesXGrid','on'; 'DefaultAxesYGrid','on'; ...
    'DefaultAxesGridColor',[0.75 0.75 0.75]; 'DefaultAxesGridAlpha',0.35; ...
    'DefaultAxesMinorGridColor',[0.75 0.75 0.75]; 'DefaultAxesMinorGridAlpha',0.2};
previous=settings;
for i=1:size(settings,1)
    previous{i,2}=get(groot,settings{i,1});
end
restore=reshape(previous.',1,[]);
cleanup=onCleanup(@() set(groot,restore{:}));
args=reshape(settings.',1,[]);
set(groot,args{:});
end

function fig=new_figure(height_cm)
fig=figure('Visible','off','Units','centimeters','Position',[2 2 16 height_cm],'Color','w');
end

function save_plot(fig,out,stem)
% A fine white border keeps exportgraphics from cropping the figure canvas.
annotation(fig,'rectangle',[0 0 1 1],'Color','w','LineWidth',0.1);
pdf=fullfile(out,[stem '.pdf']);
exportgraphics(fig,pdf,'ContentType','vector','BackgroundColor','white');
finish_exports(pdf,fullfile(out,[stem '.png']));
close(fig);
fprintf('Exported %s (16 cm PDF, 300 dpi PNG)\n',stem);
end

function finish_exports(pdf,png)
width_pt=16/2.54*72;
dpi=300;
% This release rounds PDF boxes to whole points. Adjust the blank right
% edge only, so the page is 16 cm without rescaling any drawing or type.
file=java.io.File(pdf);
try
    doc=javaMethod('loadPDF','org.apache.pdfbox.Loader',file);
catch
    doc=javaMethod('load','org.apache.pdfbox.pdmodel.PDDocument',file);
end
cleanup=onCleanup(@() doc.close());
page=doc.getPage(0);
box=page.getMediaBox();
assert(abs(double(box.getWidth())-width_pt)<1.1,'Unexpected PDF canvas width in %s',pdf);
box.setUpperRightX(single(double(box.getLowerLeftX())+width_pt));
page.setMediaBox(box);
page.setCropBox(box);
temporary=[tempname(fileparts(pdf)) '.pdf'];
doc.save(java.io.File(temporary));
% Render the PDF page at print resolution to keep the same type and canvas.
renderer=javaObject('org.apache.pdfbox.rendering.PDFRenderer',doc);
preview=renderer.renderImageWithDPI(0,single(dpi));
assert(javaMethod('write','javax.imageio.ImageIO',preview,'png',java.io.File(png)));
image_data=imread(png);
pixels_per_metre=round(dpi/0.0254);
imwrite(image_data,png,'ResolutionUnit','meter', ...
    'XResolution',pixels_per_metre,'YResolution',pixels_per_metre);
clear cleanup
movefile(temporary,pdf,'f');
end

function rgb=paper_viridis()
% Viridis RGB lookup table used in the original map export.
rgb=[0.267004, 0.004874, 0.329415;
                 0.268510, 0.009605, 0.335427;
                 0.269944, 0.014625, 0.341379;
                 0.271305, 0.019942, 0.347269;
                 0.272594, 0.025563, 0.353093;
                 0.273809, 0.031497, 0.358853;
                 0.274952, 0.037752, 0.364543;
                 0.276022, 0.044167, 0.370164;
                 0.277018, 0.050344, 0.375715;
                 0.277941, 0.056324, 0.381191;
                 0.278791, 0.062145, 0.386592;
                 0.279566, 0.067836, 0.391917;
                 0.280267, 0.073417, 0.397163;
                 0.280894, 0.078907, 0.402329;
                 0.281446, 0.084320, 0.407414;
                 0.281924, 0.089666, 0.412415;
                 0.282327, 0.094955, 0.417331;
                 0.282656, 0.100196, 0.422160;
                 0.282910, 0.105393, 0.426902;
                 0.283091, 0.110553, 0.431554;
                 0.283197, 0.115680, 0.436115;
                 0.283229, 0.120777, 0.440584;
                 0.283187, 0.125848, 0.444960;
                 0.283072, 0.130895, 0.449241;
                 0.282884, 0.135920, 0.453427;
                 0.282623, 0.140926, 0.457517;
                 0.282290, 0.145912, 0.461510;
                 0.281887, 0.150881, 0.465405;
                 0.281412, 0.155834, 0.469201;
                 0.280868, 0.160771, 0.472899;
                 0.280255, 0.165693, 0.476498;
                 0.279574, 0.170599, 0.479997;
                 0.278826, 0.175490, 0.483397;
                 0.278012, 0.180367, 0.486697;
                 0.277134, 0.185228, 0.489898;
                 0.276194, 0.190074, 0.493001;
                 0.275191, 0.194905, 0.496005;
                 0.274128, 0.199721, 0.498911;
                 0.273006, 0.204520, 0.501721;
                 0.271828, 0.209303, 0.504434;
                 0.270595, 0.214069, 0.507052;
                 0.269308, 0.218818, 0.509577;
                 0.267968, 0.223549, 0.512008;
                 0.266580, 0.228262, 0.514349;
                 0.265145, 0.232956, 0.516599;
                 0.263663, 0.237631, 0.518762;
                 0.262138, 0.242286, 0.520837;
                 0.260571, 0.246922, 0.522828;
                 0.258965, 0.251537, 0.524736;
                 0.257322, 0.256130, 0.526563;
                 0.255645, 0.260703, 0.528312;
                 0.253935, 0.265254, 0.529983;
                 0.252194, 0.269783, 0.531579;
                 0.250425, 0.274290, 0.533103;
                 0.248629, 0.278775, 0.534556;
                 0.246811, 0.283237, 0.535941;
                 0.244972, 0.287675, 0.537260;
                 0.243113, 0.292092, 0.538516;
                 0.241237, 0.296485, 0.539709;
                 0.239346, 0.300855, 0.540844;
                 0.237441, 0.305202, 0.541921;
                 0.235526, 0.309527, 0.542944;
                 0.233603, 0.313828, 0.543914;
                 0.231674, 0.318106, 0.544834;
                 0.229739, 0.322361, 0.545706;
                 0.227802, 0.326594, 0.546532;
                 0.225863, 0.330805, 0.547314;
                 0.223925, 0.334994, 0.548053;
                 0.221989, 0.339161, 0.548752;
                 0.220057, 0.343307, 0.549413;
                 0.218130, 0.347432, 0.550038;
                 0.216210, 0.351535, 0.550627;
                 0.214298, 0.355619, 0.551184;
                 0.212395, 0.359683, 0.551710;
                 0.210503, 0.363727, 0.552206;
                 0.208623, 0.367752, 0.552675;
                 0.206756, 0.371758, 0.553117;
                 0.204903, 0.375746, 0.553533;
                 0.203063, 0.379716, 0.553925;
                 0.201239, 0.383670, 0.554294;
                 0.199430, 0.387607, 0.554642;
                 0.197636, 0.391528, 0.554969;
                 0.195860, 0.395433, 0.555276;
                 0.194100, 0.399323, 0.555565;
                 0.192357, 0.403199, 0.555836;
                 0.190631, 0.407061, 0.556089;
                 0.188923, 0.410910, 0.556326;
                 0.187231, 0.414746, 0.556547;
                 0.185556, 0.418570, 0.556753;
                 0.183898, 0.422383, 0.556944;
                 0.182256, 0.426184, 0.557120;
                 0.180629, 0.429975, 0.557282;
                 0.179019, 0.433756, 0.557430;
                 0.177423, 0.437527, 0.557565;
                 0.175841, 0.441290, 0.557685;
                 0.174274, 0.445044, 0.557792;
                 0.172719, 0.448791, 0.557885;
                 0.171176, 0.452530, 0.557965;
                 0.169646, 0.456262, 0.558030;
                 0.168126, 0.459988, 0.558082;
                 0.166617, 0.463708, 0.558119;
                 0.165117, 0.467423, 0.558141;
                 0.163625, 0.471133, 0.558148;
                 0.162142, 0.474838, 0.558140;
                 0.160665, 0.478540, 0.558115;
                 0.159194, 0.482237, 0.558073;
                 0.157729, 0.485932, 0.558013;
                 0.156270, 0.489624, 0.557936;
                 0.154815, 0.493313, 0.557840;
                 0.153364, 0.497000, 0.557724;
                 0.151918, 0.500685, 0.557587;
                 0.150476, 0.504369, 0.557430;
                 0.149039, 0.508051, 0.557250;
                 0.147607, 0.511733, 0.557049;
                 0.146180, 0.515413, 0.556823;
                 0.144759, 0.519093, 0.556572;
                 0.143343, 0.522773, 0.556295;
                 0.141935, 0.526453, 0.555991;
                 0.140536, 0.530132, 0.555659;
                 0.139147, 0.533812, 0.555298;
                 0.137770, 0.537492, 0.554906;
                 0.136408, 0.541173, 0.554483;
                 0.135066, 0.544853, 0.554029;
                 0.133743, 0.548535, 0.553541;
                 0.132444, 0.552216, 0.553018;
                 0.131172, 0.555899, 0.552459;
                 0.129933, 0.559582, 0.551864;
                 0.128729, 0.563265, 0.551229;
                 0.127568, 0.566949, 0.550556;
                 0.126453, 0.570633, 0.549841;
                 0.125394, 0.574318, 0.549086;
                 0.124395, 0.578002, 0.548287;
                 0.123463, 0.581687, 0.547445;
                 0.122606, 0.585371, 0.546557;
                 0.121831, 0.589055, 0.545623;
                 0.121148, 0.592739, 0.544641;
                 0.120565, 0.596422, 0.543611;
                 0.120092, 0.600104, 0.542530;
                 0.119738, 0.603785, 0.541400;
                 0.119512, 0.607464, 0.540218;
                 0.119423, 0.611141, 0.538982;
                 0.119483, 0.614817, 0.537692;
                 0.119699, 0.618490, 0.536347;
                 0.120081, 0.622161, 0.534946;
                 0.120638, 0.625828, 0.533488;
                 0.121380, 0.629492, 0.531973;
                 0.122312, 0.633153, 0.530398;
                 0.123444, 0.636809, 0.528763;
                 0.124780, 0.640461, 0.527068;
                 0.126326, 0.644107, 0.525311;
                 0.128087, 0.647749, 0.523491;
                 0.130067, 0.651384, 0.521608;
                 0.132268, 0.655014, 0.519661;
                 0.134692, 0.658636, 0.517649;
                 0.137339, 0.662252, 0.515571;
                 0.140210, 0.665859, 0.513427;
                 0.143303, 0.669459, 0.511215;
                 0.146616, 0.673050, 0.508936;
                 0.150148, 0.676631, 0.506589;
                 0.153894, 0.680203, 0.504172;
                 0.157851, 0.683765, 0.501686;
                 0.162016, 0.687316, 0.499129;
                 0.166383, 0.690856, 0.496502;
                 0.170948, 0.694384, 0.493803;
                 0.175707, 0.697900, 0.491033;
                 0.180653, 0.701402, 0.488189;
                 0.185783, 0.704891, 0.485273;
                 0.191090, 0.708366, 0.482284;
                 0.196571, 0.711827, 0.479221;
                 0.202219, 0.715272, 0.476084;
                 0.208030, 0.718701, 0.472873;
                 0.214000, 0.722114, 0.469588;
                 0.220124, 0.725509, 0.466226;
                 0.226397, 0.728888, 0.462789;
                 0.232815, 0.732247, 0.459277;
                 0.239374, 0.735588, 0.455688;
                 0.246070, 0.738910, 0.452024;
                 0.252899, 0.742211, 0.448284;
                 0.259857, 0.745492, 0.444467;
                 0.266941, 0.748751, 0.440573;
                 0.274149, 0.751988, 0.436601;
                 0.281477, 0.755203, 0.432552;
                 0.288921, 0.758394, 0.428426;
                 0.296479, 0.761561, 0.424223;
                 0.304148, 0.764704, 0.419943;
                 0.311925, 0.767822, 0.415586;
                 0.319809, 0.770914, 0.411152;
                 0.327796, 0.773980, 0.406640;
                 0.335885, 0.777018, 0.402049;
                 0.344074, 0.780029, 0.397381;
                 0.352360, 0.783011, 0.392636;
                 0.360741, 0.785964, 0.387814;
                 0.369214, 0.788888, 0.382914;
                 0.377779, 0.791781, 0.377939;
                 0.386433, 0.794644, 0.372886;
                 0.395174, 0.797475, 0.367757;
                 0.404001, 0.800275, 0.362552;
                 0.412913, 0.803041, 0.357269;
                 0.421908, 0.805774, 0.351910;
                 0.430983, 0.808473, 0.346476;
                 0.440137, 0.811138, 0.340967;
                 0.449368, 0.813768, 0.335384;
                 0.458674, 0.816363, 0.329727;
                 0.468053, 0.818921, 0.323998;
                 0.477504, 0.821444, 0.318195;
                 0.487026, 0.823929, 0.312321;
                 0.496615, 0.826376, 0.306377;
                 0.506271, 0.828786, 0.300362;
                 0.515992, 0.831158, 0.294279;
                 0.525776, 0.833491, 0.288127;
                 0.535621, 0.835785, 0.281908;
                 0.545524, 0.838039, 0.275626;
                 0.555484, 0.840254, 0.269281;
                 0.565498, 0.842430, 0.262877;
                 0.575563, 0.844566, 0.256415;
                 0.585678, 0.846661, 0.249897;
                 0.595839, 0.848717, 0.243329;
                 0.606045, 0.850733, 0.236712;
                 0.616293, 0.852709, 0.230052;
                 0.626579, 0.854645, 0.223353;
                 0.636902, 0.856542, 0.216620;
                 0.647257, 0.858400, 0.209861;
                 0.657642, 0.860219, 0.203082;
                 0.668054, 0.861999, 0.196293;
                 0.678489, 0.863742, 0.189503;
                 0.688944, 0.865448, 0.182725;
                 0.699415, 0.867117, 0.175971;
                 0.709898, 0.868751, 0.169257;
                 0.720391, 0.870350, 0.162603;
                 0.730889, 0.871916, 0.156029;
                 0.741388, 0.873449, 0.149561;
                 0.751884, 0.874951, 0.143228;
                 0.762373, 0.876424, 0.137064;
                 0.772852, 0.877868, 0.131109;
                 0.783315, 0.879285, 0.125405;
                 0.793760, 0.880678, 0.120005;
                 0.804182, 0.882046, 0.114965;
                 0.814576, 0.883393, 0.110347;
                 0.824940, 0.884720, 0.106217;
                 0.835270, 0.886029, 0.102646;
                 0.845561, 0.887322, 0.099702;
                 0.855810, 0.888601, 0.097452;
                 0.866013, 0.889868, 0.095953;
                 0.876168, 0.891125, 0.095250;
                 0.886271, 0.892374, 0.095374;
                 0.896320, 0.893616, 0.096335;
                 0.906311, 0.894855, 0.098125;
                 0.916242, 0.896091, 0.100717;
                 0.926106, 0.897330, 0.104071;
                 0.935904, 0.898570, 0.108131;
                 0.945636, 0.899815, 0.112838;
                 0.955300, 0.901065, 0.118128;
                 0.964894, 0.902323, 0.123941;
                 0.974417, 0.903590, 0.130215;
                 0.983868, 0.904867, 0.136897;
                 0.993248, 0.906157, 0.143936;];
end
