function prepare_echo(scanFile)
% Build the Echo model from the full-acquisition benchmark template.
% Run from the benchmark root with the Pogo MATLAB readers on the path.
caseDir = fullfile('data','pogo','echo','full');
stem = 'a0_50k_echo_full';
template = fullfile('data','pogo','three_blob','full','a0_50k_three_blob_full');
input = fullfile(caseDir,[stem '.pogo-inp']);
if isfile(input)
    error('Echo input already exists: %s',input)
end
if ~isfolder(caseDir), mkdir(caseDir); end

scan = load(scanFile,'gzd','gcircd','d');
sourceLoss = max(0,-scan.d-0.05);
assert(all(isfinite(sourceLoss),'all'),'Non-finite source scan depths')
[axial,circumferential] = ndgrid(scan.gzd,scan.gcircd);
mask = sourceLoss > 0;
points = [axial(mask),circumferential(mask)];
hull = points(convhull(points),:);
diameter = max(hypot(hull(:,1)-hull(:,1).',hull(:,2)-hull(:,2).'),[],'all');
centre = (max(hull)+min(hull))/2;
scale = 198/diameter; % Allow 2 mm for the cubic interpolant and mesh sampling.
x = (-585:585)'*1e-3;
y = x;
[X,Y] = ndgrid(x,y);
interp = griddedInterpolant({scan.gzd(:),scan.gcircd(:)},sourceLoss,'spline','none');
loss = interp(X*1000/scale+centre(1),Y*1000/scale+centre(2));
loss(~isfinite(loss)) = 0;
loss = max(loss,0);
% Remove spline tails outside the support defined by linear interpolation.
interp.Method = 'linear';
support = interp(X*1000/scale+centre(1),Y*1000/scale+centre(2));
loss(~isfinite(support) | support<=0) = 0;
loss = 0.005*loss/max(loss,[],'all');
thickness_m = 0.010-loss;

points = [X(loss>0),Y(loss>0)];
hull = points(convhull(points),:);
footprint_diameter_m = max(hypot(hull(:,1)-hull(:,1).',hull(:,2)-hull(:,2).'),[],'all');
min_height_m = min(thickness_m,[],'all')/10;
% Hex8 mapping from the unit cube: x and y remain regular and thickness
% is bilinear in each cell. The determinant is dx*dy*thickness/10.
min_jacobian_m3 = 1e-6*min_height_m/8; % Natural coordinates [-1,1]^3.
max_slope_x = max(abs(diff(thickness_m,1,1)),[],'all')/1e-3;
max_slope_y = max(abs(diff(thickness_m,1,2)),[],'all')/1e-3;
scaled_jacobian_bound = 1/sqrt((1+max_slope_x^2)*(1+max_slope_y^2));
assert(footprint_diameter_m <= 0.200,'FE footprint exceeds 200 mm')
assert(min_jacobian_m3 > 0 && scaled_jacobian_bound >= 0.5,'Poor Echo element quality')
fprintf('Echo: diameter %.2f mm, min height %.3f mm, min Jacobian %.3g m^3, scaled Jacobian >= %.3f\n', ...
    1e3*footprint_diameter_m,1e3*min_height_m,min_jacobian_m3,scaled_jacobian_bound);
save(fullfile(caseDir,[stem '_truth.mat']),'x','y','thickness_m', ...
    'scale','centre','scanFile','footprint_diameter_m','min_height_m','min_jacobian_m3','scaled_jacobian_bound','-v7');
fig = figure('Visible','off');
imagesc(x*1000,y*1000,thickness_m.'*1000); axis xy image; xlim([-140,140]); ylim([-140,140]);
clim([5,10]); cb=colorbar; cb.Label.String='Remaining thickness (mm)';
xlabel('x (mm)'); ylabel('y (mm)'); title('Echo source scan on the FE grid');
exportgraphics(fig,fullfile(caseDir,[stem '_geometry.png']),'Resolution',180);
close(fig);

% Copy the template and replace only its node coordinates. This retains the
% mesh connectivity, absorbing layer, time axis, receivers and all 256 shots.
part = [input '.part'];
copyfile([template '.pogo-inp'],part);
fid = fopen(part,'r+','ieee-le');
assert(fid >= 0,'Cannot open template copy');
closer = onCleanup(@() fclose(fid));
header = readBinaryText(fid,20);
assert(strcmp(header,'%pogo-inp'),'Expected sectioned Pogo header');
version = fread(fid,2,'int32');
assert(version(1)==1 && version(2)>=14,'Unexpected template file version');
[sectionSize,~] = skipToFileSection(fid,'nodes');
nNodes = fread(fid,1,'uint32');
nodesPerLayer = numel(thickness_m);
assert(nNodes==11*nodesPerLayer && sectionSize==4+12*nNodes,'Unexpected template nodes or precision');
for k=0:10
    offset = ftell(fid);
    xyz = fread(fid,[3,nodesPerLayer],'single=>single');
    assert(max(abs(double(xyz(1,:)).'-X(:)))<1e-7 && ...
        max(abs(double(xyz(2,:)).'-Y(:)))<1e-7,'Unexpected template grid ordering');
    xyz(3,:) = single(k/10*thickness_m(:));
    assert(fseek(fid,offset,'bof')==0,'Could not seek to the coordinates');
    assert(fwrite(fid,xyz,'single')==numel(xyz),'Incomplete coordinate write');
    assert(fseek(fid,0,'cof')==0,'Could not switch from writing to reading');
end
clear closer
copyfile([template '_acquisition.npz'],fullfile(caseDir,[stem '_acquisition.npz']));
movefile(part,input);
fprintf('Wrote %s\n',input);
end
