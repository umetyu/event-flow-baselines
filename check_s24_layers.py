"""Read-only CPU diagnostic for S24. Run from its code directory with EVFLOW_DATA set.
Keep check_s23_affine.py on PYTHONPATH. CSV epochs are one-based.
The latest state changes during training. Use only trusted local run directories."""
import csv
import sys
from pathlib import Path
import torch
from check_s23_affine import config, sample
from models.model import EVFlowNet


def layers(net, stack):
    u = net.multires_unet
    x = net.hebbian(stack)
    yield 'input', x
    for i, enc in enumerate(u.encoders, 1):
        tag = 'enc'+str(i)
        z = enc.conv2d(x)
        assert enc.activation == torch.relu and enc.norm is None
        yield tag+'pre', z
        x = z.relu()
        yield tag, x
    for i, b in enumerate(u.resblocks, 1):
        assert b.activation == torch.relu and b.norm is None and b.downsample is None
        tag = 'res'+str(i)
        a = b.conv1(x).relu()
        yield tag+'branch', a
        z = x + b.conv2(a)
        yield tag+'pre', z
        x = torch.nn.functional.leaky_relu(z, .01) if getattr(b, 'leaky_output', False) else z.relu()
        yield tag, x
    yield 'pool', x.mean((2, 3))
    z = net.affine.fc(x.mean((2, 3)))
    yield 'linear', z
    yield 'params', z.tanh()


@torch.no_grad()
def measure(net, stack, label, w):
    stats = {}
    for batch in stack.split(4):
        for tag, x in layers(net, batch, bypass):
            if tag not in stats:
                stats[tag] = [x[0].clone(), 0, 0, -float('inf'), 0., 0]
            s = stats[tag]
            s[1] += int((x.flatten(1).abs().amax(dim=1) == 0).sum())
            s[2] += int((x > 0).sum())
            s[3] = max(s[3], float(x.max()))
            s[4] = max(s[4], float((x - s[0]).abs().max()))
            s[5] += x.numel()
    for tag, (_, zeros, pos, peak, diff, size) in stats.items():
        w.writerow([*label, 'original', tag, len(stack), zeros, pos/size, peak, diff])


def main():
    torch.set_num_threads(1)
    runs = Path("affine_retry.txt").read_text().splitlines()
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['run','epoch','split','probe','layer','n','zero_windows','positive_fraction','max','max_abs_diff_vs_first'])
    samples = {s: sample(runs[0], s) for s in ['train','od2']}
    for name in runs:
        net = EVFlowNet(config(name)['model'].copy()).eval()
        p, = Path('../runs',name,'mlruns').glob('*/*/artifacts/checkpoints')
        for epoch in (20, 'latest'):
            if epoch == 'latest':
                # Only load the local training process's own trusted optimizer checkpoint.
                ck = torch.load(p/'last_state.pth', map_location='cpu', weights_only=False)
                epoch = int(ck['epoch'])+1
                state = ck['model']
            else:
                state = torch.load(p/('epoch_%04d.pth'%(epoch-1)), map_location='cpu', weights_only=True)
            net.load_state_dict(state)
            for split, stack in samples.items():
                measure(net, stack, (name[:6],epoch,split), w)
                sys.stdout.flush()


if __name__ == '__main__':
    main()
