CONFIGS = {
    "scodellini": "scodellini-unet.yaml",
    "ingranaggi": "ingranaggi-unet.yaml",
    "testaviti": "testaviti-unet.yaml",
}

rule all:
    input:
        expand("snakemake_done/{name}.done", name=CONFIGS.keys())

rule run_vit:
    output:
        "snakemake_done/{name}.done"
    params:
        config=lambda wc: CONFIGS[wc.name]
    shell:
        """
        mkdir -p snakemake_done logs
        python mask2former.py -c {params.config} > logs/{wildcards.name}.log 2>&1
        touch {output}
        """