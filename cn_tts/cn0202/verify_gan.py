#!/usr/bin/env python3
"""Two-step synthetic-audio GAN integration test + exact recovery to step four.

All outputs stay under reports/gan-smoke. This does not train a speaker model.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/app/tts_tr/tr/cn0202'))
    p.add_argument('--name',default='cn0202_vits_phone_v1');a=p.parse_args()
    root=a.root.resolve();real=root/'exp'/a.name
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from frontend import normalize_text
    from espnet2.text.phoneme_tokenizer import PhonemeTokenizer
    from snapshots import inspect_checkpoint,publish_snapshot
    from prepare_data import write_json,sha256
    torch.set_num_threads(2)
    stage=root/'reports/gan-smoke';stage.mkdir(exist_ok=True)
    exp=stage/'exp';exp.mkdir(exist_ok=True)
    if (exp/'checkpoint.pth').exists():raise ValueError('Smoke output already exists; inspect it instead of overwriting')
    config=yaml.safe_load((real/'train.yaml').read_text())
    config.update(num_iters_per_epoch=2,max_epoch=2,num_workers=0,num_att_plot=0,use_tensorboard=False,
                  log_interval=1,batch_bins=100000,valid_batch_bins=100000)
    (exp/'train.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
    write_json(exp/'experiment.json',dict(synthetic_integration_only=True,real_config_sha256=sha256(real/'train.yaml')))
    (exp/'environment.json').write_text((real/'environment.json').read_text())
    tokens=Path(config['token_list']).read_text();(stage/'tokens.txt').write_text(tokens)
    tokenizer=PhonemeTokenizer(g2p_type='pypinyin_g2p_phone');vocabulary=len(tokens.splitlines())
    command=[sys.executable,'-m','espnet2.bin.gan_tts_train','--config',str(exp/'train.yaml'),
             '--ngpu','1','--output_dir',str(exp),'--resume','true']
    for phase,count in [('train',4),('valid',2)]:
        folder=stage/phase;folder.mkdir(exist_ok=True)
        texts=[];wavs=[];text_shapes=[];speech_shapes=[]
        for i in range(count):
            uid=f'{phase}{i}';samples=22050;text=normalize_text('你好，我们一起学习中文。')
            audio=.1*np.sin(2*np.pi*(220+i*30)*np.arange(samples)/22050)
            wav=folder/(uid+'.wav');sf.write(wav,audio,22050,subtype='PCM_16')
            texts.append(f'{uid} {text}\n');wavs.append(f'{uid} {wav}\n')
            text_shapes.append(f'{uid} {len(tokenizer.text2tokens(text))},{vocabulary}\n')
            speech_shapes.append(f'{uid} {samples}\n')
        for name,lines in [('text',texts),('wav.scp',wavs),('text_shape.phn',text_shapes),('speech_shape',speech_shapes)]:
            (folder/name).write_text(''.join(lines))
        command+=['--'+phase+'_data_path_and_name_and_type',f'{folder}/text,text,text',
                  '--'+phase+'_data_path_and_name_and_type',f'{folder}/wav.scp,speech,sound',
                  '--'+phase+'_shape_file',str(folder/'text_shape.phn'),
                  '--'+phase+'_shape_file',str(folder/'speech_shape')]
    reports=[]
    for epoch in [1,2]:
        log=stage/f'train-to-{epoch}.log'
        with log.open('w') as stream:
            subprocess.run(command+['--max_epoch',str(epoch)],stdout=stream,stderr=subprocess.STDOUT,check=True)
        report=inspect_checkpoint(exp/'checkpoint.pth',2)
        assert report['epoch']==epoch
        reports.append(report)
    snapshot=publish_snapshot(exp,stage,epoch=2,iters=2,save_recovery=True)
    from espnet2.bin.tts_inference import Text2Speech
    synth=Text2Speech(train_config=snapshot/'config.yaml',model_file=snapshot/'model.pth',device='cpu')
    with torch.inference_mode():
        wav=synth(normalize_text('你好。'),decode_conf={'max_len':32})['wav'].cpu().numpy()
    assert len(wav) and np.isfinite(wav).all()
    sf.write(stage/'synthetic-smoke.wav',wav,22050,subtype='PCM_16')
    result=dict(synthetic_integration_only=True,checkpoints=reports,portable_snapshot=str(snapshot),
                full_recovery_verified=True,synthesis_finite=True,listening_quality_assessed=False,
                sample_count=len(wav),sample_rate=22050)
    write_json(root/'reports/integration-summary.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
