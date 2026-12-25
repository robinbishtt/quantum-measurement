function plots()
%PLOTS  Generate publication-quality figures for the quantum measurement bound.
%
%   Writes vector EPS (for the paper) and 600-DPI PNG (for previewing) to
%   the figures/eps/ and figures/png/ folders. Runs in MATLAB or GNU Octave.
%
%   Run: cd src/matlab && plots

% Add this folder to the path so the physics functions resolve.
thisdir = fileparts(mfilename('fullpath'));
if isempty(which('tau_measurement', '-file'))
    addpath(thisdir);
end

rootdir = fullfile(thisdir, '..', '..');
outdir_eps = fullfile(rootdir, 'figures', 'eps');
outdir_png = fullfile(rootdir, 'figures', 'png');
if ~exist(outdir_eps, 'dir')
    mkdir(outdir_eps);
end
if ~exist(outdir_png, 'dir')
    mkdir(outdir_png);
end

% ---- Publication style: serif fonts, clean axes ----
set(0, 'DefaultFigureColor', [1 1 1]);
set(0, 'DefaultTextFontName', 'Serif');
set(0, 'DefaultTextFontSize', 9);
set(0, 'DefaultAxesFontSize', 8);
set(0, 'DefaultAxesLineWidth', 0.8);
set(0, 'DefaultLineLineWidth', 1.4);

W1 = 3.4;   % inches wide — standard single-column journal width
H1 = 2.1;   % inches tall — landscape orientation
global W1 H1;

fig_model();
fig_N_scaling();
fig_gamma_scaling();
fig_fidelity();
fig_darwinism();
fprintf('done -> %s and %s\n', outdir_png, outdir_eps);
end

% ---------------------------------------------------------------
% Figure 1: measurement model schematic (system -> channel -> fragments)
% ---------------------------------------------------------------
function fig_model()
    global W1 H1;
    fig = figure('Color','w','Position',[100 100 W1*100 H1*100]);
    ax = axes('Parent',fig,'XLim',[0 10],'YLim',[0 6.4], ...
        'XTick',[],'YTick',[],'Box','off');
    axes(ax);
    hold on;
    axis equal;

    circle = @(x,y,r,col) rectangle('Position',[x-r y-r 2*r 2*r], ...
        'Curvature',[1 1], 'FaceColor',col,'EdgeColor','none');

    % System S.
    circle(1.8, 3.05, 1.0, [0.118 0.463 0.729]); % blue
    text(1.8,3.05,'$S$','HorizontalAlignment','center', ...
        'VerticalAlignment','middle','FontSize',12,'Color','w','FontWeight','bold');
    text(1.8,1.62,'$|\psi\rangle=\sum_i c_i |s_i\rangle$', ...
        'HorizontalAlignment','center','VerticalAlignment','top', ...
        'FontSize',7,'Color',[0.33 0.33 0.33]);

    % Quantum channel E_t.
    rectangle('Position',[3.55 2.15 2.1 1.7], ...
        'Curvature',[0.15 0.15], 'EdgeColor',[0.33 0.33 0.33], ...
        'FaceColor',[0.97 0.97 0.97], 'LineWidth',0.9);
    text(4.6,3.28,'$\mathcal{E}_t$','HorizontalAlignment','center', ...
        'VerticalAlignment','middle','FontSize',11,'Color','k');
    text(4.6,2.52,'quantum channel','HorizontalAlignment','center', ...
        'VerticalAlignment','middle','FontSize',6.5,'Color',[0.47 0.47 0.47]);

    % S -> channel arrow.
    arrow_line([2.85 3.05],[3.55 3.05],[0.33 0.33 0.33],1.1);

    % Environment fragments.
    cols = [0.749 0.094 0.161;   % red
            1 0.494 0.055;       % orange
            0.173 0.627 0.173];  % green
    ey = [4.45 3.05 1.65];
    for k = 1:3
        circle(8.15, ey(k), 0.62, cols(k,:));
        text(8.15,ey(k),sprintf('$E_%d$',k), ...
            'HorizontalAlignment','center','VerticalAlignment','middle', ...
            'FontSize',8,'Color','w','FontWeight','bold');
        arrow_line([5.75 3.05],[7.55 ey(k)],[0.33 0.33 0.33],0.9);
    end

    % Bound time arrow below channel.
    arrow_line([3.55 0.62],[5.75 0.62],[0.33 0.33 0.33],1.0);
    text(4.65,0.38,'$t \geq \tau_{\mathcal{M}}$', ...
        'HorizontalAlignment','center','VerticalAlignment','top', ...
        'FontSize',8,'Color',[0.33 0.33 0.33]);

    % Bound equation box.
    text(4.95,6.12,'$\tau_{\mathcal{M}} \geq \frac{\ln N}{2\pi\gamma}$', ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontSize',9,'Color','k');
    rectangle('Position',[2.9 5.88 4.1 0.48],'Curvature',[0.3 0.3], ...
        'FaceColor',[0.992 0.953 0.78],'EdgeColor',[0.7 0.7 0.7],'LineWidth',0.7);

    set(ax,'XLim',[0 10],'YLim',[0 6.4]);
    save_fig(fig,'f1_model');
end

function arrow_line(p1,p2,col,lw)
    % Draw an arrow in data coordinates on the current axes: shaft + head.
    line([p1(1) p2(1)],[p1(2) p2(2)],'Color',col,'LineWidth',lw);
    dx = p2(1)-p1(1); dy = p2(2)-p1(2);
    L = hypot(dx,dy); if L==0, return; end
    ux = dx/L; uy = dy/L;
    h = 0.28;
    px = -uy; py = ux;
    base = p2 - h*[ux uy];
    left = base + 0.5*h*[px py];
    right = base - 0.5*h*[px py];
    patch([p2(1) left(1) right(1)],[p2(2) left(2) right(2)], ...
        'FaceColor',col,'EdgeColor','none');
end

% ---------------------------------------------------------------
% Figure 2: bound vs N (log-log)
% ---------------------------------------------------------------
function fig_N_scaling()
    global W1 H1;
    fig = figure('Color','w','Position',[100 100 W1*100 H1*100]);
    ax = axes('Parent',fig);
    axes(ax);
    N = logspace(log10(2),6,600);
    tau_ns = tau_measurement(N,1e9)*1e9;
    loglog(N,tau_ns,'Color',[0.118 0.463 0.729],'LineWidth',1.6);

    marks = [2 1e3 1e6];
    cols = [0.749 0.094 0.161; 1 0.494 0.055; 0.173 0.627 0.173];
    hold on;
    for k = 1:3
        Nv = marks(k); tv = tau_measurement(Nv,1e9)*1e9;
        scatter(Nv,tv,28,cols(k,:),'filled','MarkerEdgeColor',[1 1 1], ...
            'LineWidth',0.6);
        text(Nv,tv,sprintf('%.2f ns',tv),'HorizontalAlignment','left', ...
            'VerticalAlignment','bottom','FontSize',7,'Color',cols(k,:));
    end
    xlabel('Number of outcomes $N$');
    ylabel('$\tau_{\mathcal{M}}$ (ns)');
    title('Bound vs $N$, $\gamma/2\pi = 1$ GHz', 'FontSize', 8);
    set(ax,'XScale','log','YScale','log');
    grid on; set(ax,'GridColor',[0.8 0.8 0.8],'GridLineStyle',':');
    set(ax,'TickDir','in');
    save_fig(fig,'f2_Nscale');
end

% ---------------------------------------------------------------
% Figure 3: bound vs coupling gamma (log-log)
% ---------------------------------------------------------------
function fig_gamma_scaling()
    global W1 H1;
    fig = figure('Color','w','Position',[100 100 W1*100 H1*100]);
    ax = axes('Parent',fig);
    axes(ax);
    gamma = logspace(2,10,800);
    tau_s = tau_measurement(2,gamma);
    loglog(gamma,tau_s,'Color',[0.416 0.353 0.753],'LineWidth',1.6); % purple

    regimes = [1e2 1e5 1e9];
    cols = [0.173 0.627 0.173; 1 0.494 0.055; 0.118 0.463 0.729];
    lbls = {'optical lattice','NV center','circuit QED'};
    hold on;
    for k = 1:3
        gv = regimes(k); tv = tau_measurement(2,gv);
        scatter(gv,tv,30,cols(k,:),'filled','MarkerEdgeColor',[1 1 1], ...
            'LineWidth',0.6);
        text(gv,tv,lbls{k},'HorizontalAlignment','left', ...
            'VerticalAlignment','bottom','FontSize',6.5,'Color',cols(k,:));
    end
    xlabel('$\gamma/2\pi$ (Hz)');
    ylabel('$\tau_{\mathcal{M}}$ (s)');
    title('Bound vs coupling, $N=2$', 'FontSize', 8);
    set(ax,'XScale','log','YScale','log');
    grid on; set(ax,'GridColor',[0.8 0.8 0.8],'GridLineStyle',':');
    set(ax,'TickDir','in');
    save_fig(fig,'f3_gamma');
end

% ---------------------------------------------------------------
% Figure 4: fidelity vs integration time
% ---------------------------------------------------------------
function fig_fidelity()
    global W1 H1;
    fig = figure('Color','w','Position',[100 100 W1*100 H1*100]);
    ax = axes('Parent',fig);
    axes(ax);
    gamma_vals = [1e8 1e9 1e10];
    cols = [0.173 0.627 0.173; 0.118 0.463 0.729; 0.749 0.094 0.161];
    lbls = {'$\gamma/2\pi = 0.1$ GHz','$\gamma/2\pi = 1$ GHz', ...
        '$\gamma/2\pi = 10$ GHz'};
    hold on;
    for k = 1:3
        gamma = gamma_vals(k);
        tau_M = tau_measurement(2,gamma);
        tau_arr = linspace(0,4*tau_M,1000);
        F = fidelity(tau_arr,tau_M,gamma);
        plot(tau_arr./tau_M,F,'Color',cols(k,:),'LineWidth',1.4);
    end
    % vertical reference line tau = tau_M
    xline_ref = line([1 1],[0.45 1.05],'Color',[0.33 0.33 0.33], ...
        'LineStyle','--','LineWidth',0.9);
    % horizontal reference lines
    line([0 4],[1 1],'Color',[0.7 0.7 0.7],'LineStyle',':','LineWidth',0.7);
    line([0 4],[0.5 0.5],'Color',[0.7 0.7 0.7],'LineStyle',':','LineWidth',0.7);
    xlabel('$\tau / \tau_{\mathcal{M}}$');
    ylabel('Fidelity $F$');
    title('Fidelity vs integration time');
    set(ax,'YLim',[0.45 1.05],'XLim',[0 4]);
    legend('$\tau = \tau_{\mathcal{M}}$','Location','southwest', ...
        'Box','on','EdgeColor',[0.33 0.33 0.33],'FontSize',7.5);
    set(ax,'TickDir','in');
    grid on; set(ax,'GridColor',[0.8 0.8 0.8],'GridLineStyle',':');
    save_fig(fig,'f4_fidelity');
end

% ---------------------------------------------------------------
% Figure 5: objectivity timescale vs redundancy
% ---------------------------------------------------------------
function fig_darwinism()
    global W1 H1;
    fig = figure('Color','w','Position',[100 100 W1*100 H1*100]);
    ax = axes('Parent',fig);
    axes(ax);
    R = logspace(0,20,800);
    gamma = 1e14;

    d_S_vals = [1e5 1e10 1e23];
    cols = [1 0.494 0.055; 0.118 0.463 0.729; 0.749 0.094 0.161];
    lbls = {'$d_S = 10^{5}$','$d_S = 10^{10}$','$d_S = 10^{23}$'};
    hold on;
    for k = 1:3
        tau_ps = tau_objectivity(d_S_vals(k),R,gamma)*1e12;
        loglog(R,tau_ps,'Color',cols(k,:),'LineWidth',1.4);
    end
    tau_macro = tau_objectivity(1e23,1e20,gamma)*1e12;
    scatter(1e20,tau_macro,30,[0.749 0.094 0.161],'filled', ...
        'MarkerEdgeColor',[1 1 1],'LineWidth',0.6);
    text(1e20,tau_macro,sprintf('%.2f ps',tau_macro), ...
        'HorizontalAlignment','right','VerticalAlignment','bottom', ...
        'FontSize',6.5,'Color',[0.749 0.094 0.161]);
    xlabel('Redundancy $R$');
    ylabel('$\tau_{\rm obj}$ (ps)');
    title('Objectivity timescale, $\gamma = 10^{14}\ s^{-1}$');
    set(ax,'XScale','log','YScale','log');
    legend(lbls,'Location','northwest','Box','on','EdgeColor',[0.33 0.33 0.33], ...
        'FontSize',8);
    set(ax,'TickDir','in');
    grid on; set(ax,'GridColor',[0.8 0.8 0.8],'GridLineStyle',':');
    save_fig(fig,'f5_darwin');
end

% ---------------------------------------------------------------
% Helper: save current figure as EPS + 300-DPI PNG
% ---------------------------------------------------------------
function save_fig(fig,name)
    rootdir = fullfile(fileparts(mfilename('fullpath')), '..', '..');
    fpath_eps = fullfile(rootdir, 'figures', 'eps', name);
    fpath_png = fullfile(rootdir, 'figures', 'png', name);
    print(fig,'-depsc',[fpath_eps '.eps']);
    print(fig,'-dpng','-r300',[fpath_png '.png']);
    close(fig);
    fprintf('saved %s\n',name);
end
