"""Copy project to /tmp/hala, strip null bytes, verify syntax."""
import os, shutil, ast

src = '/sessions/magical-funny-turing/mnt/Prototype project/health-ai-lab-audit'
dst = '/tmp/hala'

if os.path.exists(dst):
    shutil.rmtree(dst)

SKIP = {'__pycache__', '.git'}

for root, dirs, files in os.walk(src):
    dirs[:] = [d for d in dirs if d not in SKIP]
    rel = os.path.relpath(root, src)
    dst_root = os.path.join(dst, rel)
    os.makedirs(dst_root, exist_ok=True)
    for f in files:
        src_p = os.path.join(root, f)
        dst_p = os.path.join(dst_root, f)
        if f.endswith('.py'):
            data = open(src_p, 'rb').read().replace(b'\x00', b'')
            open(dst_p, 'wb').write(data)
        elif not f.endswith('.pyc'):
            shutil.copy2(src_p, dst_p)

print('Copied to /tmp/hala')

errors = []
for root, dirs, files in os.walk(dst):
    dirs[:] = [d for d in dirs if d not in SKIP]
    for f in files:
        if f.endswith('.py'):
            p = os.path.join(root, f)
            try:
                ast.parse(open(p).read())
            except SyntaxError as e:
                errors.append(f'{f}: {e}')

if errors:
    for e in errors:
        print('SYNTAX ERROR:', e)
else:
    print('All syntax OK')
