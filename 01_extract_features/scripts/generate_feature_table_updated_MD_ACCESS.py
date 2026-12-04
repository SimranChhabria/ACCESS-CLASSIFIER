##ADAPTED FROM R SCRIPT (GDD-RF classifier)
#IMPORTS
import numpy as np
import pandas as pd
from pyfaidx import Fasta
import sys, os
import joblib
from functools import lru_cache
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import hydra
from omegaconf import DictConfig, OmegaConf

#----
# Clinical Features :
#--------

def clinical_features(feature_table, train = False):
	##OPTIMIZED 
	feature_table = feature_table.assign(SEX = feature_table.GENDER.fillna('Unknown'), #Fix NA in gender
										 Sex_F = (feature_table.GENDER.str.upper()=='FEMALE').astype(int), #biological sex - binary if == female (default male)
										 MSI_Score = feature_table.MSI_SCORE.where((feature_table.MSI_SCORE != -1) & (feature_table.MSI_SCORE.notna()), 0), #MSI SCORE (default = 0 if NA or -1)
										 MSI_High = (feature_table.MSI_TYPE=='Instable').astype(int), #Binary indicator of MSI High - 1 if true, 0 if stable/indeterminate
										 Sample_Primary = (feature_table.SAMPLE_TYPE == 'Primary').astype(int)) #binary for met vs primary
	return feature_table

#---
# Purity:
#       Purpose : Label samples based on their vaf
#       Method  : vaf < 0.05 - low_genomic_content; else train
#       Output  : "Classification Category"
#------

def purity_est(feature_table, maf_all_somatic):
	##OPTIMIZED 
	#use maf with germline, somatic and unknown
	maf_all_somatic= maf_all_somatic.assign(t_depth=maf_all_somatic.t_alt_count + maf_all_somatic.t_ref_count)
	maf_all_somatic = maf_all_somatic.assign(t_var_freq=lambda x: x.t_alt_count / x.t_depth)

	#get max vaf and max logr
	max_vaf = maf_all_somatic.groupby('SAMPLE_ID', sort=False)['t_var_freq'].max().reset_index()
	max_vaf.columns = ['SAMPLE_ID', 'max_vaf']


	#merge and fill purity values
	purity_estimate = max_vaf 
	feature_table = pd.merge(feature_table, purity_estimate, on='SAMPLE_ID', how='left')
	feature_table = feature_table.assign(max_vaf=feature_table.max_vaf.fillna(0))
	
	#filter low purity    
	low_purity_mask = ((feature_table.max_vaf < 0.05) | (feature_table.max_vaf < 0))
	feature_table.loc[low_purity_mask, 'Classification_Category'] = 'low_genomic_content'
	feature_table.loc[~low_purity_mask, 'Classification_Category'] = 'train'
	feature_table = feature_table.drop(['max_vaf'], axis=1)
	return feature_table


#----
# TMB : not done for ACCESS samples 
#-------

def tumor_mutational_burden(feature_table, maf_somatic, impact):
	##OPTIMIZED
	if impact == False:
		feature_table = feature_table.assign(LogSNV_Mb=0, LogINDEL_Mb=0)
	else:
		#count and merge on SNV, INDEL counts
		snv_count = maf_somatic[maf_somatic.Variant_Type == 'SNP']['SAMPLE_ID'].value_counts().reset_index()
		snv_count.columns = ['SAMPLE_ID', 'SNVCount']

		indel_count = maf_somatic[maf_somatic.Variant_Type.isin(['INS', 'DEL'])]['SAMPLE_ID'].value_counts().reset_index()
		indel_count.columns = ['SAMPLE_ID', 'INDELCount']

		mutation_count = snv_count.merge(indel_count, on = 'SAMPLE_ID', how = 'outer')
		feature_table = feature_table.merge(mutation_count, on = 'SAMPLE_ID', how = 'left')
		feature_table.SNVCount = feature_table['SNVCount'].fillna(0)
		feature_table.INDELCount = feature_table['INDELCount'].fillna(0)
		feature_table = feature_table.assign(SEQ_ASSAY_ID=feature_table.SAMPLE_ID.str[-3:])

		#constants/definitions
		norm = 1e6
		canonical_capture_area = {'IM3':896665, 'IM5':1016478, 'IM6':1139322, 'IM7':1213770}
		panel_id_dic = {'IM3':0, 'IM5':1, 'IM6':2, 'IM7':3}

		capture_areas = feature_table.SEQ_ASSAY_ID.map(canonical_capture_area).fillna(canonical_capture_area['IM7'])
		normalization_factor = capture_areas / norm

		feature_table = feature_table.assign(LogSNV_Mb=np.log10((feature_table.SNVCount / normalization_factor) + 1),
											 LogINDEL_Mb=np.log10((feature_table.INDELCount / normalization_factor) + 1),
											 panel_id=feature_table.SEQ_ASSAY_ID.map(panel_id_dic))
		feature_table = feature_table.drop(['SNVCount', 'INDELCount', 'SEQ_ASSAY_ID'], axis = 1)
	return feature_table

#-----
# Mutations : 
#           Purpose : capture nonsyn mutationsa and Truncating Mutations
#           Output  : "GENE_NAME" (0 or 1) and "GENE_NAME_TRUC" (0 or 1)
# ---------- 

def mutations(maf): 
	##OPTIMIZED
	#only nonsyn consequences
	nonsyn_consequences = ["missense_variant", "stop_gained", "frameshift_variant", "splice_donor_variant", 
	"splice_acceptor_variant", "inframe_insertion", "inframe_deletion", "stop_lost", "exon_loss_variant",
	"disruptive_inframe_deletion", "disruptive_inframe_insertion", "start_lost",
	"splice_region_variant", "coding_sequence_variant", "protein_altering_variant"] 

	nonsyn = ','.join(nonsyn_consequences)
	maf = maf.assign(rel_cons= [any(con in nonsyn for con in cons.split(',')) for cons in maf.Consequence])

	mut_nonsyn = maf[(maf.rel_cons==True)]
	
	#add TERTp 
	TERTp = maf[(maf.Hugo_Symbol=='TERT') & (maf.Consequence=='upstream_gene_variant')]
	TERTp = TERTp.assign(Hugo_Symbol = TERTp.Hugo_Symbol.replace({'TERT':'TERTp'}))
	mut_nonsyn = pd.concat([mut_nonsyn, TERTp])
	
	#aggregate across patients, make sure grabbing any version of the nonsyn consequence and using only 1 or 0
	#mutations_nonsyn = pd.crosstab(index=mut_nonsyn['SAMPLE_ID'], columns=[mut_nonsyn['Hugo_Symbol']], values=mut_nonsyn['vaf'], aggfunc='mean').reset_index().fillna(0)	
	mutations_nonsyn = pd.crosstab(index=mut_nonsyn['SAMPLE_ID'], columns=[mut_nonsyn['Hugo_Symbol']]).reset_index()
	mutations_nonsyn.iloc[:,1:] = np.where(mutations_nonsyn.iloc[:,1:]>=1,1,0)
	return mutations_nonsyn
	return mutations_nonsyn



def truncating_mutations(maf):
	##OPTIMIZED    
	#only truncating mutations
	trunc_consequences = ["stop_gained", "frameshift_variant", "splice_donor_variant",
			   "splice_acceptor_variant", "stop_lost", "exon_loss_variant"] 
	trunc = ','.join(trunc_consequences)
	maf = maf.assign(rel_cons_trunc= [any(con in trunc for con in cons.split(',')) for cons in maf.Consequence])
	   
	mut_trunc = maf[(maf.rel_cons_trunc==True)]
	
	#aggregate across patients, make sure grabbing any version of the nonsyn consequence and using only 1 or 0
	#mutations_trunc = pd.crosstab(index=mut_trunc['SAMPLE_ID'], columns=[mut_trunc['Hugo_Symbol']], values=mut_trunc['vaf'], aggfunc='mean').reset_index().fillna(0)
	mutations_trunc = pd.crosstab(index=mut_trunc['SAMPLE_ID'], columns=[mut_trunc['Hugo_Symbol']]).reset_index()
	mutations_trunc.iloc[:,1:] = np.where(mutations_trunc.iloc[:,1:]>=1,1,0)
	return mutations_trunc
	return mutations_trunc



#-----
# Focal Copy Number Alteraions 
#           Purpose : Homologous Deletion or Amplication
#           Output  : "GENE_NAME_Amp" or "GENE_NAME_HomDel"
#-------------

def focal_cna(cn):
	##OPTIMIZED
	cna = cn.groupby('Hugo_Symbol', sort=False).sum()
	
	#amplification if cna fold change >= 2, deletion if <= -2
	amp_data = (cna >= 2).astype(int).T.add_suffix('_Amp')
	del_data = (cna <= -2).astype(int).T.add_suffix('_HomDel')
	
	#concat and reset index
	cna_data = pd.concat([amp_data, del_data], axis=1).reset_index()
	cna_data = cna_data.rename(columns={'index': 'SAMPLE_ID'})
	
	return cna_data


#-------
# Arm level copy - Broad CNA (NOT USED FOR ACCESS)
#       Purpose : From seg file, compute arm level changes , Fraction of genome altered and breakpoints
#       Outputs : CNA_Burden, FGA , n_breakpoints
# ---------     

@lru_cache(maxsize=1)
def load_cytoband_table(code_folder):
	##OPTIMIZED
	cytoband_table = pd.read_table(code_folder + 'cytoband_table.txt')
	cytoband_table = cytoband_table[cytoband_table.chr != 'Y'].copy()
	cytoband_table['length'] = cytoband_table.end - cytoband_table.start + 1
	return cytoband_table

def broad_cna(seg, log_ratio_threshold, code_folder):
	##OPTIMIZED
	seg_all = seg.copy()
	seg_filtered = seg[(seg.num_mark >= 10) & (seg.chrom != 'Y')].copy()
	cytoband_table = load_cytoband_table(code_folder)

	#iterate over chromosomes
	seg_data_list = []
	for chrom in seg_filtered.chrom.unique():
		chrom_seg = seg_filtered[seg_filtered.chrom == chrom]
		chrom_arms = cytoband_table[cytoband_table.chr == chrom]
		
		#iterate over arms
		for _, arm_row in chrom_arms.iterrows():
			arm = arm_row['arm']
			arm_start, arm_end = arm_row['start'], arm_row['end']
			arm_len = arm_end - arm_start + 1
			
			#overlap of arm and the seg file for the chromosome
			overlap_mask = (chrom_seg.start <= arm_end) & (chrom_seg.end >= arm_start)
			if not overlap_mask.any():
				continue

			#get width of overlap
			sub_seg = chrom_seg[overlap_mask].copy()
			sub_seg['width'] = np.maximum(0, np.minimum(arm_end, sub_seg.end) - np.maximum(arm_start, sub_seg.start) + 1)
			
			#assign deletions if <= -log_ratio_threshold (.2), amp if >= lrt
			for cna_type, condition in [('Del', sub_seg.seg_mean <= -log_ratio_threshold),
										('Amp', sub_seg.seg_mean >= log_ratio_threshold)]:
				cna_seg = sub_seg[condition]
				if not cna_seg.empty:
					coverage = cna_seg.groupby('SAMPLE_ID', sort=False)['width'].sum() / arm_len
					#if subseg region is at least .5 of the arm
					coverage_df = coverage[coverage >= 0.5].reset_index()
					coverage_df.columns = ['SAMPLE_ID', 'coverage']
					coverage_df['CNA'] = f'{cna_type}_{arm}'
					seg_data_list.append(coverage_df)

	#return empty dataframe if no copy number info
	if not seg_data_list:
		empty_result = pd.DataFrame(columns=['SAMPLE_ID', 'CN_Burden', 'FGA'])
		return empty_result.fillna(0)
		
	#final arm level results
	seg_data = pd.concat(seg_data_list, ignore_index=True)
	seg_data = pd.crosstab(seg_data.SAMPLE_ID, seg_data.CNA, dropna=False).reset_index()
	
	#calculate FGA, CN_Burden per sample
	seg_filtered = seg_filtered.assign(width=seg_filtered.end - seg_filtered.start + 1)
	seg_all = seg_all.assign(width=seg_all.end - seg_all.start)
	
	#cn_burden - width_relevant / total width *100 for num_mark > 10 and not y_chrom) 
	tot_cov = seg_filtered.groupby('SAMPLE_ID', sort=False)['width'].sum().reset_index()
	rel_cov = seg_filtered[seg_filtered.seg_absmean >= log_ratio_threshold].groupby('SAMPLE_ID', sort=False)['width'].sum().reset_index()
	cn_burden_dt = pd.merge(tot_cov, rel_cov, on='SAMPLE_ID', suffixes=['_total', '_relevant'])
	cn_burden_dt['CN_Burden'] = 100 * np.round(cn_burden_dt.width_relevant / cn_burden_dt.width_total.replace(0, np.nan), 3) 

	#fga - same calculation but no filters, not a percentile
	tot_cov_fga = seg_all.groupby('SAMPLE_ID', sort=False)['width'].sum().reset_index()
	rel_cov_fga = seg_all[seg_all.seg_absmean >= log_ratio_threshold].groupby('SAMPLE_ID', sort=False)['width'].sum().reset_index()
	fga_dt = pd.merge(tot_cov_fga, rel_cov_fga, on='SAMPLE_ID', suffixes=['_total', '_relevant'])
	fga_dt['FGA'] = np.round(fga_dt.width_relevant / fga_dt.width_total.replace(0, np.nan), 4)

	#n breakpoints - number of lines in the seg file
	n_breakpoints = seg_all.groupby('SAMPLE_ID').count()['chrom'].reset_index()
	n_breakpoints.columns = ['SAMPLE_ID', 'n_breakpoints']
	
	#merge and return
	seg_result = pd.merge(seg_data, cn_burden_dt[['SAMPLE_ID', 'CN_Burden']], on='SAMPLE_ID', how='right')
	seg_result = pd.merge(seg_result, fga_dt[['SAMPLE_ID', 'FGA']], on='SAMPLE_ID', how='right')
	seg_result = pd.merge(seg_result, n_breakpoints, on = 'SAMPLE_ID', how = 'right')
	
	return seg_result.fillna(0)


#----
# Fusions :
#       Purpose : Intragenic and Intergenic fusion
#       Output  : 8 and 2 
#---------

def fusions(SV, panel_folder):
	##OPTIMIZED
	#grab fusions, intragenic fusions
	fusion_list = pd.read_csv(panel_folder + "fusions.txt", sep = '\t')
	fusion_genes = set(fusion_list[~(fusion_list.Gene_Fusion.isna())].Gene_Fusion)
	fusion_intragenic = set(fusion_list[~(fusion_list.Intragenic_Fusion.isna())].Intragenic_Fusion) 
	#SV_data = SV[(SV.Hugo_Symbol.isin(fusion_genes)) ] #each fusion is listed twice per sample with each fusion partner
	intergenic_dic = {}
	intragenic_dic = {}
	for gene in fusion_genes:
		intergenic_dic[gene] = gene + '_fusion'
	for fusion in fusion_intragenic:
		gene = fusion.split('-intragenic')[0]
		intragenic_dic[gene] = gene + '_SV'
	SV_data = SV[(SV.Site1_Hugo_Symbol.isin(intergenic_dic.keys()))|(SV.Site2_Hugo_Symbol.isin(intergenic_dic.keys()))|(SV.Site1_Hugo_Symbol.isin(intragenic_dic.keys()))|(SV.Site2_Hugo_Symbol.isin(intragenic_dic.keys()))] #each fusion is listed twice per sample with each fusion partner
	SV_data_1 = SV_data.assign(fusion_label = SV_data.Site1_Hugo_Symbol.replace(intergenic_dic))
	SV_data_1 = SV_data_1[~SV_data_1.Site2_Hugo_Symbol.isna()]
	SV_data_2 = SV_data.assign(fusion_label = SV_data.Site2_Hugo_Symbol.replace(intergenic_dic))
	SV_data_intra = SV_data[(SV_data.Site1_Hugo_Symbol.isin(intragenic_dic.keys())&SV_data.Site2_Hugo_Symbol.isna())]
	SV_data_intra = SV_data_intra.assign(fusion_label = SV_data_intra.Site1_Hugo_Symbol.replace(intragenic_dic))
	SV_data = pd.concat([SV_data_1, SV_data_2, SV_data_intra])
	SV_data = SV_data[SV_data.fusion_label.isin(intergenic_dic.values())|SV_data.fusion_label.isin(intragenic_dic.values())]
	#aggregate by patient: reset_index() added to get the first column too
	SV_data = pd.crosstab(index = SV_data.SAMPLE_ID, columns = SV_data.fusion_label).reset_index()
	SV_data.iloc[:,1:] = np.where(SV_data.iloc[:,1:]>=1,1,0)
	return SV_data


#----
# Fusions :
#       Purpose : Identify the hotspots
#       Output  : "GENE_NAME_hotspot"
#---------

def hotspots(maf, code_folder):
	##OPTIMIZED 
	#load hotspot list
	hotspot_list = pd.read_csv(code_folder + 'final_hotspot_list.csv', index_col = 0)
	maf = maf.assign(Hotspot_Label = [str(hs) + str(hgsvp) for hs, hgsvp in zip(maf.Hugo_Symbol, maf.HGVSp_Short)])
	nonsyn_consequences = ["missense_variant", "stop_gained", "frameshift_variant", "splice_donor_variant", 
	"splice_acceptor_variant", "inframe_insertion", "inframe_deletion", "stop_lost", "exon_loss_variant",
	"disruptive_inframe_deletion", "disruptive_inframe_insertion", "start_lost"] #could maybe change these ? 
	nonsyn = ','.join(nonsyn_consequences)
	maf = maf.assign(rel_cons= [any(con in nonsyn for con in cons.split(',')) for cons in maf.Consequence])
	mut_hs = maf[(maf.rel_cons==True)&(maf.Hotspot_Label.isin(hotspot_list.Hotspot_Label))]
	
	#aggregate across patients - allele level, gene level
	hotspots_d = pd.crosstab(index=mut_hs['SAMPLE_ID'], columns=[mut_hs['Hugo_Symbol']]).reset_index()
	hotspots_d.columns = ['SAMPLE_ID'] + [i + '_hotspot' for i in hotspots_d.columns[1:]]
	#hotspots_d_allele = pd.crosstab(index=mut_hs['SAMPLE_ID'], columns=[mut_hs['Hotspot_Label']], values=mut_hs['vaf'], aggfunc='mean').reset_index()
	hotspots_d_allele = pd.crosstab(index=mut_hs['SAMPLE_ID'], columns=[mut_hs['Hotspot_Label']]).reset_index()
	hotspots_d = hotspots_d.merge(hotspots_d_allele, on = 'SAMPLE_ID')
	hotspots_d.iloc[:,1:] = np.where(hotspots_d.iloc[:,1:]>=1,1,0)
	hotspots_d.columns = [col.replace('p.', '.') for col in hotspots_d]
	return hotspots_d


#------
# Substitution Count : 
#               Purpose : Adding the 96 SBS counts + using these counts for Signature
#               Method  : Identify reference and alt allele and use hg19 to get the flanking bases and include counts 
#               Output  : 96 SBS 
#--------- 

def sbs_counts(maf_all):
	##OPTIMIZED
	#load fasta
	ref_fasta = Fasta(genome_fasta)
	maf = maf_all[(maf_all.Variant_Type== 'SNP')]
	maf = maf.assign(ident = maf.Chromosome + '_' + (maf.Start_Position - 2).astype(str) + '_' + (maf.End_Position + 1).astype(str))
	
	#classify substitutions from unknown, germline SNP mutations in the maf
	substitution_order = ["ACAA", "ACAC", "ACAG", "ACAT", "CCAA", "CCAC", "CCAG", "CCAT", "GCAA", "GCAC", "GCAG", "GCAT", "TCAA", "TCAC", "TCAG", "TCAT", "ACGA", "ACGC", "ACGG", "ACGT", "CCGA", "CCGC", "CCGG", "CCGT", "GCGA", "GCGC", "GCGG", "GCGT", "TCGA", "TCGC", "TCGG", "TCGT", "ACTA", "ACTC", "ACTG", "ACTT", "CCTA", "CCTC", "CCTG", "CCTT", "GCTA", "GCTC", "GCTG", "GCTT", "TCTA", "TCTC", "TCTG", "TCTT", "ATAA", "ATAC", "ATAG", "ATAT", "CTAA", "CTAC", "CTAG", "CTAT", "GTAA", "GTAC", "GTAG", "GTAT", "TTAA", "TTAC", "TTAG", "TTAT", "ATCA", "ATCC", "ATCG", "ATCT", "CTCA", "CTCC", "CTCG", "CTCT", "GTCA", "GTCC", "GTCG", "GTCT", "TTCA", "TTCC", "TTCG", "TTCT", "ATGA", "ATGC", "ATGG", "ATGT", "CTGA", "CTGC", "CTGG", "CTGT", "GTGA", "GTGC", "GTGG", "GTGT", "TTGA", "TTGC", "TTGG", "TTGT"]
	pyrimidines = ['C', 'T']
	purines = ['G', 'A']
	swap_dic = {'A':'T','T':'A','C':'G','G':'C'}
	
	complement_map = str.maketrans('ATGC', 'TACG')  
	
	fasta_dic = {}
	for ident in set(maf.ident):
		chrom_num, start_str, end_str = ident.split('_')
		seq = ref_fasta['chr' + chrom_num][int(start_str):int(end_str)].seq.upper()
		if seq[1] in pyrimidines:
			fasta_dic[ident] = seq
		else:
			fasta_dic[ident] = seq.translate(complement_map)[::-1]
			
	maf = maf.assign(ref_tri = maf.ident.map(fasta_dic))
	is_pyrimidine = maf.Reference_Allele.isin(pyrimidines)
	swapped_alt = maf.Tumor_Seq_Allele2.map(swap_dic)
	maf = maf.assign(norm_alt = np.where(is_pyrimidine, maf.Tumor_Seq_Allele2, swapped_alt))
	maf = maf.assign(transition_form = maf.ref_tri.str[:2] + maf.norm_alt + maf.ref_tri.str[-1])

	#aggregate across patients and fill any missing
	sigs_data_raw = pd.crosstab(index=maf['SAMPLE_ID'], columns=maf['transition_form'])
	sigs_data_norm = sigs_data_raw.div(sigs_data_raw.sum(axis=1), axis=0)
	sigs_data_norm = sigs_data_norm.reindex(columns = substitution_order, fill_value = 0).reset_index()[['SAMPLE_ID'] + substitution_order]
	sigs_data_raw = sigs_data_raw.reindex(columns = substitution_order, fill_value = 0).reset_index()[['SAMPLE_ID'] + substitution_order]
	return sigs_data_raw, sigs_data_norm


#------
# Signature : 
#               Purpose : Adding the 8 Signatures
#               Method  : Using logistic regression model trained on known signature patterns from 46k IMPACT to predict signature using 96 SBS as features
#               Output  : 8 signature patterns 
#--------- 


def extract_sigs(sig_train_all, sig_train, sig_test, sig_predict, code_folder):
	##OPTIMIZED 
	sig_res_df = []
	sig_labels = ['Sig_Age', 'Sig_APOBEC', 'Sig_BRCA', 'Sig_Smoking', 'Sig_MMR', 'Sig_UV', 'Sig_TMZ', 'Sig_POLE']
	sbs_labels = ["ACAA", "ACAC", "ACAG", "ACAT", "CCAA", "CCAC", "CCAG", "CCAT", "GCAA", "GCAC", "GCAG", "GCAT", "TCAA", "TCAC", "TCAG", "TCAT", "ACGA", "ACGC", "ACGG", "ACGT", "CCGA", "CCGC", "CCGG", "CCGT", "GCGA", "GCGC", "GCGG", "GCGT", "TCGA", "TCGC", "TCGG", "TCGT", "ACTA", "ACTC", "ACTG", "ACTT", "CCTA", "CCTC", "CCTG", "CCTT", "GCTA", "GCTC", "GCTG", "GCTT", "TCTA", "TCTC", "TCTG", "TCTT", "ATAA", "ATAC", "ATAG", "ATAT", "CTAA", "CTAC", "CTAG", "CTAT", "GTAA", "GTAC", "GTAG", "GTAT", "TTAA", "TTAC", "TTAG", "TTAT", "ATCA", "ATCC", "ATCG", "ATCT", "CTCA", "CTCC", "CTCG", "CTCT", "GTCA", "GTCC", "GTCG", "GTCT", "TTCA", "TTCC", "TTCG", "TTCT", "ATGA", "ATGC", "ATGG", "ATGT", "CTGA", "CTGC", "CTGG", "CTGT", "GTGA", "GTGC", "GTGG", "GTGT", "TTGA", "TTGC", "TTGG", "TTGT"]
	
	# Check if all models already exist
	models_exist = all(os.path.exists(code_folder + '/' + col + '_model.sav') for col in sig_labels)
	
	if models_exist:
		print("All models already exist. Loading existing models...")
		# Load existing results file if it exists
		results_file = code_folder + 'signature_results.csv'
		sig_res_df_loaded = pd.read_csv(results_file, index_col=0)
		sig_res_df = sig_res_df_loaded.values.tolist()
	
	else:
		print("Training new models...")
		#first test to see that extrapolating works well for the training and testing set that has pre-calculated signature values
		train_x = np.array(sig_train[sbs_labels])
		train_y_all = sig_train[sig_labels]
		test_x = np.array(sig_test[sbs_labels])
		test_y_all = sig_test[sig_labels]
		#test models
		for col in train_y_all.columns:
			train_y = np.array(train_y_all[col])
			test_y = np.array(test_y_all[col])
			model = LogisticRegression()
			model.fit(train_x, train_y)
			train_y_pred = model.predict(train_x)
			train_acc = accuracy_score(train_y, train_y_pred)
			test_y_pred = model.predict(test_x)
			test_y_df = pd.DataFrame(test_y_pred)
			test_y_df.columns = ['preds']
			test_acc = accuracy_score(test_y, test_y_pred)
			test_precision = precision_score(test_y, test_y_pred)
			test_sensitivity = recall_score(test_y, test_y_pred)
			test_y_df = test_y_df.assign(true = test_y, SAMPLE_ID = sig_test.SAMPLE_ID.values)
			test_y_df.to_csv(code_folder + col + '_model_res.csv')
			sig_res_df.append([col, test_acc, test_precision, test_sensitivity, 'testing', len(test_y_df[test_y_df.preds==0]), len(test_y_df[test_y_df.preds==1])])
			print('col:', col, 'testing accuracy:', test_acc, 'dist:', test_y_df.preds.value_counts())
		print('-----')
		#train models with full dataset
		train_x = np.array(sig_train_all[sbs_labels])
		train_y_all = sig_train_all[sig_labels]
		for col in train_y_all.columns:
			train_y = np.array(train_y_all[col])
			model = LogisticRegression()
			model.fit(train_x, train_y)
			train_y_pred = model.predict(train_x)
			train_y_df = pd.DataFrame(train_y_pred)
			train_y_df.columns = ['preds']
			train_acc = accuracy_score(train_y, train_y_pred)
			train_precision = precision_score(train_y, train_y_pred)
			train_sensitivity = recall_score(train_y, train_y_pred)

			#print('col:', col, 'training accuracy:', train_acc, 'dist:', train_y_df.preds.value_counts())
			sig_res_df.append([col, train_acc, train_precision, train_sensitivity, 'training', len(train_y_df[train_y_df.preds==0]), len(train_y_df[train_y_df.preds==1])])

			#save model
			filename = col + '_model.sav'
			joblib.dump(model, filename)
		
	#run on samples that dont have data (this always runs regardless of whether models existed)
	test_x = np.array(sig_predict[sbs_labels])
	new_sigs = []
	for col in sig_labels:
		filename =  code_folder + col + '_model.sav'
		model = joblib.load(filename)
		test_y_pred = model.predict(test_x)
		test_y_df = pd.DataFrame(test_y_pred)
		test_y_df.columns = ['preds']
		#print('col:', col, 'dist:', test_y_df.preds.value_counts())
		if not models_exist:  # Only append to results if we didn't load existing results
			sig_res_df.append([col, 'NA', 'NA', 'NA', 'on test set', len(test_y_df[test_y_df.preds==0]), len(test_y_df[test_y_df.preds==1])])
		new_sigs.append(test_y_pred)
	
	new_sigs = pd.DataFrame(new_sigs).T
	new_sigs.columns = sig_labels
	new_sigs = new_sigs.assign(SAMPLE_ID = sig_predict.SAMPLE_ID.values)
	new_sigs = pd.concat([sig_train_all[sig_labels + ['SAMPLE_ID']], new_sigs]).drop_duplicates().fillna(0)
	
	# Save results only if we trained new models or if results file didn't exist
	if not models_exist or not os.path.exists(code_folder + 'signature_results.csv'):
		sig_res_df = pd.DataFrame(sig_res_df)
		sig_res_df.columns = ['sig', 'accuracy', 'precision', 'recall', 'label', 'called negative', 'called positive']
		sig_res_df.to_csv(code_folder + 'signature_results.csv')
	
	return new_sigs


#------
# Oncogenic genes : ** THIS FUNCTION IS DIFFERENT FROM MD UPDATED 
#              Purpose : Adding the onco genes : CLINVAR
#              Output  : "GENE_NAME_ONCOGENIC"
#--------- 


def add_onco(new, code_folder, alt_names_dic, gene_list, ident='XS'):
	fusion_cols = {col for col in new.columns if 'SV' in col or 'fusion' in col}

	# Load oncogenic mutations table and filter by sample identifier
	onco_table = pd.read_table(code_folder + 'data_clinical_sample_somatic.oncokb.txt')
	onco_table = onco_table[onco_table['SAMPLE_ID'].str.contains(ident)].reset_index(drop=True)

	onco_table = onco_table.assign(
		mutations=onco_table['ONCOGENIC_MUTATIONS'].fillna('').str.split(';')
	)

	# Explode and strip whitespace
	exploded = onco_table[['SAMPLE_ID', 'mutations']].explode('mutations')
	exploded = exploded.assign(mutations=exploded['mutations'].str.strip())
	exploded = exploded[exploded['mutations'] != ''].copy()

	# --- Gene mutations (non-fusion) ---
	exploded_g = exploded[~exploded.mutations.str.lower().str.endswith('fusion')].copy()
	exploded_g = exploded_g.assign(gene=exploded_g['mutations'].str.split(' ').str[0])
	exploded_g = exploded_g[exploded_g['gene'].notna() & (exploded_g['gene'] != '')].copy()
	exploded_g = exploded_g.assign(gene=exploded_g['gene'].map(alt_names_dic).fillna(exploded_g['gene']))
	exploded_g = exploded_g.assign(gene_oncogenic=exploded_g['gene'] + '_ONCOGENIC')
	gene_onco_matrix = exploded_g.groupby(['SAMPLE_ID', 'gene_oncogenic']).size().unstack(fill_value=0)

	# --- Fusion mutations ---
	exploded_f = exploded[exploded.mutations.str.lower().str.endswith('fusion')].copy()
	exploded_f = exploded_f.assign(
		fusion=exploded_f.mutations
			.str.replace(' fusion', '', case=False, regex=False)
			.str.replace('-AS1', '', regex=False)
			.str.replace('NKX2-1', 'NKX2.1', regex=False)
			.str.replace('NKX3-1', 'NKX3.1', regex=False)
			.str.strip()
	)
	alt_names_dic['NKX2.1'] = 'NKX2-1'
	alt_names_dic['NKX3.1'] = 'NKX3-1'

	exploded_f = exploded_f.assign(
		fusion_1=exploded_f.fusion.str.split('-').str[0].replace(alt_names_dic),
		fusion_2=exploded_f.fusion.str.split('-').str[1].replace(alt_names_dic)
	)

	# Keep only fusions where at least one partner has a matching _fusion or _SV column in `new`
	def has_fusion_col(gene):
		return int(f"{gene}_fusion" in fusion_cols or f"{gene}_SV" in fusion_cols)

	exploded_f = exploded_f.assign(
		fusion_1_onco=exploded_f.fusion_1.apply(has_fusion_col),
		fusion_2_onco=exploded_f.fusion_2.apply(has_fusion_col)
	)
	exploded_f = exploded_f[(exploded_f.fusion_1_onco == 1) | (exploded_f.fusion_2_onco == 1)]

	if not exploded_f.empty:
		fusion_matrix_1 = exploded_f[exploded_f.fusion_1_onco == 1].pivot_table(
			index='SAMPLE_ID', columns='fusion_1', aggfunc='size', fill_value=0)
		fusion_matrix_2 = exploded_f[exploded_f.fusion_2_onco == 1].pivot_table(
			index='SAMPLE_ID', columns='fusion_2', aggfunc='size', fill_value=0)
		fus_onco_matrix = fusion_matrix_1.add(fusion_matrix_2, fill_value=0).fillna(0)
		fus_onco_matrix.columns = [i + '_ONCOGENIC' for i in fus_onco_matrix.columns]
		onco_matrix = gene_onco_matrix.add(fus_onco_matrix, fill_value=0).fillna(0)
	else:
		onco_matrix = gene_onco_matrix

	onco_matrix = (onco_matrix > 0).astype(int)
	onco_matrix = pd.merge(onco_matrix, pd.DataFrame(columns=[i + '_ONCOGENIC' for i in gene_list if i + '_ONCOGENIC' not in onco_matrix.columns], index=onco_matrix.index).fillna(0), left_index=True, right_index=True)
	return onco_matrix.reset_index()

#------
# Pathways: ** 
#              Purpose : Adding pathways
#              Output  : _PATH
#--------- 


def add_pathways(ft, pathways):
	##OPTIMIZED
	pw_df = {'SAMPLE_ID':ft.SAMPLE_ID.values}
	for pw in set(pathways.Pathway):
		geneset = list(pathways[pathways.Pathway==pw].Hugo_Symbol.unique())
		colnames = geneset.copy()
		colnames.extend([i + '_Amp' for i in geneset])
		colnames.extend([i + '_HomDel' for i in geneset])
		colnames.extend([i + '_fusion' for i in geneset])
		colnames = [i for i in colnames if i in ft.columns]
		path_alts = ft[colnames]
		pw_title = pw.replace(' ','_').upper().replace('-', '_')
		pw_df[pw_title + '_PATHWAY'] = path_alts.any(axis = 1).astype(int)
	pw_df = pd.DataFrame(pw_df)
	return pw_df

#----- MAIN FUNCTION ----#
def run_ft_panel(maf_all_somatic, maf_panel, cn_panel, feature_table_panel, SV_panel, onco_table, alt_names_dic, gene_list, ident, germline, code_folder, panel_folder):
	#only include MSK IMPACT 505 genes for other calculations
	maf_new = maf_panel[maf_panel.Hugo_Symbol.isin(gene_list)]
	cn_new = cn_panel[cn_panel.Hugo_Symbol.isin(gene_list)] #UNCOMMENT WHEN DONE EDITING

	if germline == False:
	#separate maf into somatic vs unknown & somatic
		maf_all = maf_new[maf_new.Mutation_Status!='GERMLINE'] #only not-germline
		maf_somatic = maf_new[maf_new.Mutation_Status=='SOMATIC'] #only somatic
	else: 
	#include germline
		maf_all = maf_new
		maf_somatic = maf_new

	#extract clinical features (gender, MSI Score)
	feature_table_panel = clinical_features(feature_table_panel)
	feature_table_panel = feature_table_panel[['PATIENT_ID', 'SAMPLE_ID', 'MONTH_ADDED', 'WEEK_ADDED', 'GENE_PANEL','CANCER_TYPE', 'CANCER_TYPE_DETAILED', 'Cancer_Type', 'SAMPLE_TYPE', 'PRIMARY_SITE', 'METASTATIC_SITE', 'ANCESTRY_LABEL', 'YOST_INDEX_IMPUTED_MEDIAN', 'CURRENT_AGE_DEID', 'SEX', 'MSI_SCORE', 'MSI_TYPE','CVR_TMB_SCORE','Sex_F', 'MSI_Score', 'MSI_High', 'Sample_Primary']]
	feature_table_panel = feature_table_panel[feature_table_panel.SAMPLE_ID.str.contains(ident)]
	#remove low purity #UNCOMMENT WHEN DONE EDITING
	feature_table_panel = purity_est(feature_table_panel, maf_all_somatic)
	print(f'clinical integrated - ', ident)
	print(feature_table_panel.head())

	#mutations #UNCOMMENT WHEN DONE EDITING
	feature_table_panel = tumor_mutational_burden(feature_table_panel, maf_all_somatic, impact = False)
	feature_table_panel = feature_table_panel.merge(mutations(maf_somatic), on = 'SAMPLE_ID', how = 'left').fillna(0)
	feature_table_panel = feature_table_panel.merge(truncating_mutations(maf_somatic), on = 'SAMPLE_ID', how = 'left', suffixes = [None, '_TRUNC']).fillna(0)
	print('mutations integrated - ', ident)

	#hotspots
	feature_table_panel = feature_table_panel.merge(hotspots(maf_somatic, code_folder), on = 'SAMPLE_ID', how = 'left').fillna(0)
	print('hotspots integrated - ', ident)

	#cn
	feature_table_panel = feature_table_panel.merge(focal_cna(cn_new), on = 'SAMPLE_ID', how = 'left').fillna(0)
	print('cn integrated - ', ident)

	#oncogenic
	feature_table_panel = feature_table_panel.merge(add_onco(feature_table_panel, code_folder, alt_names_dic, gene_list), on='SAMPLE_ID', how='left').fillna(0)
	print('oncogenic integrated - ', ident)

	return feature_table_panel

	
#-- Read the config.yaml file 
@hydra.main(config_path=".", config_name="generate_ft_access", version_base=None)
def main(cfg: DictConfig):
	repository_folder = cfg.repository_folder
	code_folder = cfg.code_folder
	panel_folder = cfg.panel_folder
	out_folder = cfg.out_folder
	impact = cfg.impact
	access = cfg.access
	global genome_fasta
	genome_fasta = cfg.genome_fasta

	#load clinical data
	data_clinical_sample = pd.read_table(repository_folder + 'data_clinical_sample.txt', skiprows = 4)
	print(f'pre_merge:\n{data_clinical_sample.GENE_PANEL.value_counts()}')
	data_clinical_patient = pd.read_table(repository_folder + 'data_clinical_patient.txt', skiprows = 4)
	data_clinical_ancestry = pd.read_table(repository_folder + 'data_clinical_supp_ancestry.txt', skiprows = 5)
	data_clinical_sample = pd.merge(data_clinical_sample, data_clinical_patient)
	data_clinical_sample = pd.merge(data_clinical_sample, data_clinical_ancestry, how = 'left')
	data_clinical_sample = data_clinical_sample.assign(ANCESTRY_LABEL = data_clinical_sample.ANCESTRY_LABEL.fillna('None'))
	data_clinical_sample = data_clinical_sample[data_clinical_sample.SAMPLE_ID.str.contains('XS')] #only looking at MSK-ACCESS patients
	print(f'post_merge:\n{data_clinical_sample.GENE_PANEL.value_counts()}')

	#load cancertypes
	input_cancertypes = pd.read_table(code_folder + "tumor_type_final.txt") #need to fix
	feature_table = pd.merge(data_clinical_sample, input_cancertypes, how = 'left', on = ['CANCER_TYPE', 'CANCER_TYPE_DETAILED'])
	print(f'first ft:\n{feature_table.GENE_PANEL.value_counts()}')
	# April 2026 release: some gliomas have blank CANCER_TYPE/DETAILED but keep retired OncoTree codes
	retired_glioma_codes = {'GBM', 'AASTR', 'AODG', 'DIPG', 'AOAST', 'OAST'}
	fallback = feature_table.Cancer_Type.isna() & feature_table.ONCOTREE_CODE.isin(retired_glioma_codes)
	feature_table.loc[fallback, 'Cancer_Type'] = 'Glioma'
	print(f'retired OncoTree code fallback -> Glioma: {fallback.sum()} samples')
	feature_table.Cancer_Type = feature_table.Cancer_Type.fillna('other')
	feature_table = feature_table.assign(Classification_Category = ['train' if ct != 'other' else 'other' for ct in feature_table.Cancer_Type])

	cn = pd.read_csv(repository_folder + 'data_CNA.txt', sep='\t')
	SV = pd.read_csv(repository_folder + 'data_sv.txt', sep='\t')
	SV = SV.rename({'Tumor_Sample_Barcode':'SAMPLE_ID', 'Sample_ID':'SAMPLE_ID'}, axis = 1)

    #Mutations 
	maf = pd.read_table(repository_folder + 'data_mutations_extended.txt', skiprows = 1)
	maf = maf.rename({'Tumor_Sample_Barcode':'SAMPLE_ID'}, axis =1)
	maf = maf.assign(Consequence = maf.Consequence.fillna(''))
	maf = maf.assign(vaf = maf.t_alt_count / (maf.t_alt_count + maf.t_ref_count))
	maf = maf.sort_values(by = 'SAMPLE_ID')


    #Pathways
	pathways = pd.read_excel(code_folder + 'pathway_genes_12sets.xlsx')
	pathways.columns = ['Hugo_Symbol', 'Pathway', 'Panel']
	pathways = pathways.assign(Panel = pathways.Panel.replace({341:'IM3', 410:'IM5', 468: 'IM6', 505:'IM7'}))

	#Oncogenic
	onco_table = pd.read_table(code_folder + 'data_clinical_sample_somatic.oncokb.txt')
	onco_table = onco_table[onco_table['SAMPLE_ID'].str.contains('XS')].reset_index(drop=True)
	onco_table = onco_table[~onco_table.ONCOGENIC_MUTATIONS.isna()]


    #add germline or not
	germline = cfg.germline
	if germline==False:
		maf_all_somatic = maf[maf.Mutation_Status=='SOMATIC'] #calculate purity estimates, TMB from all detected somatic mutations, not just impact-341 
		germ_label = ''
	else: 
		maf_all_somatic = maf
		germ_label = '_germline'

	#------ UPDATED BASED ON THE ACCESS PANELS -------#

	gene_list = pd.read_excel(panel_folder + 'ACCESS-GENE-LIST.xlsx', sheet_name = 'ACCESS-list')
	gene_list.columns = ['Hugo_Symbol', 'RefSeq', 'Exons', 'Codons','Panel']
	alt_names = pd.read_excel(code_folder + 'gene_alias.xlsx')
	alt_names_dic = alt_names.set_index("Input")['Approved.symbol'].to_dict()

	gene_129 = gene_list[gene_list.Panel == 'ACCESS-129'].Hugo_Symbol.replace(alt_names_dic).values
	gene_146 = gene_list[gene_list.Panel.isin(['ACCESS-129', 'ACCESS-146'])].Hugo_Symbol.replace(alt_names_dic).values
	

	maf.Hugo_Symbol = maf.Hugo_Symbol.replace(alt_names_dic)
	cn.Hugo_Symbol = cn.Hugo_Symbol.replace(alt_names_dic)
	pathways.Hugo_Symbol = pathways.Hugo_Symbol.replace(alt_names_dic)


	#if separating by panels - calculate mutations, copy number separately
	panel_sep = cfg.panel_sep
	if panel_sep:
		ft_xs1 = run_ft_panel(maf_all_somatic, maf, cn, feature_table, SV, onco_table, alt_names_dic, gene_129, 'XS1', germline, code_folder, panel_folder)
		ft_xs2 = run_ft_panel(maf_all_somatic, maf, cn, feature_table, SV, onco_table, alt_names_dic, gene_146, 'XS2', germline, code_folder, panel_folder)
		# Track which sample IDs belong to each panel so we can split later
		panel_sample_ids = {
			'XS1': set(ft_xs1.SAMPLE_ID),
			'XS2': set(ft_xs2.SAMPLE_ID),
		}
		feature_table = pd.concat([ft_xs1, ft_xs2])
		panel_label = ''
		print(f'after ft gen: {len(ft_xs1)}, {len(ft_xs2)}')
	else:
		#all ACCESS samples (XS1 + XS2), features from the union of panel genes (ACCESS-146 = superset of 129)
		#genes not on a sample's panel are 0 (not assayed, indistinguishable from wild type)
		feature_table= run_ft_panel(maf_all_somatic, maf, cn, feature_table, SV, onco_table, alt_names_dic, gene_146, 'XS', germline, code_folder,panel_folder)
		panel_label = '_146'


	print('loads completed')


    #things that can be added after all the initial runs
	sbs_counts_raw, sbs_counts_norm = sbs_counts(maf_all_somatic)
	feature_table = feature_table.merge(sbs_counts_norm, on = 'SAMPLE_ID', how = 'left').fillna(0)
	print('sbs counts integrated')
	#feature_table = feature_table.merge(broad_cna(seg, log_ratio_threshold = .2, code_folder = code_folder), on = 'SAMPLE_ID', how = 'left').fillna(0)
	print('copy number integrated')
	#fusions
	feature_table = feature_table.merge(fusions(SV, panel_folder), on = 'SAMPLE_ID', how = 'left').fillna(0)
	print('fusions integrated')
	#add signatures
	sig_truthset = pd.read_csv(code_folder + 'sig_truthset.csv', sep=',', index_col = 0)
	sig_train, sig_test = train_test_split(sig_truthset, test_size=0.2)
	#models are trained on raw SBS counts (sig_truthset scale) - swap the normalized columns already merged into
	#feature_table back out for raw counts here, so prediction-time scale matches training-time scale
	sbs_labels = [c for c in sbs_counts_raw.columns if c != 'SAMPLE_ID']
	sig_predict = feature_table[~feature_table.SAMPLE_ID.isin(sig_truthset.SAMPLE_ID.values)]
	sig_predict = sig_predict.drop(columns = sbs_labels).merge(sbs_counts_raw, on = 'SAMPLE_ID', how = 'left').fillna(0)
	new_sigs = extract_sigs(sig_truthset, sig_train, sig_test, sig_predict, code_folder = code_folder)
	feature_table = pd.merge(feature_table, new_sigs, on = 'SAMPLE_ID', how = 'left')
	print('signatures integrated')
	feature_table = pd.merge(feature_table, add_pathways(feature_table, pathways), how = 'left')
	print('pathways integrated')

	feature_table = feature_table.drop([i for i in feature_table.columns if 'Unnamed' in i], axis = 1)

	# Save combined file
	file_path = f'{out_folder}access_genomic_ft{germ_label}_vaf.csv'
	feature_table.to_csv(file_path, index=False)
	print(f'Saved combined feature table ({len(feature_table)} samples) → {file_path}')

	# Save one CSV per panel when panel_sep is enabled
	if panel_sep:
		# Map each panel to its gene set (ACCESS-146 is a superset of ACCESS-129)
		panel_gene_sets = {
			'XS1': set(gene_129),
			'XS2': set(gene_146),
		}
		# Full universe of ACCESS gene names — used to detect gene-specific columns
		all_panel_genes = set(gene_146)

		for panel_id, sample_ids in panel_sample_ids.items():
			panel_ft = feature_table[feature_table.SAMPLE_ID.isin(sample_ids)].copy()
			panel_genes = panel_gene_sets[panel_id]

			# Drop gene-specific columns whose gene is not in this panel.
			# A column is gene-specific when its prefix (before the first '.' or '_')
			# matches a known ACCESS gene name.  Non-gene columns (SBS labels,
			# pathway strings, signatures, metadata, …) are kept as-is.
			cols_to_keep = []
			for col in panel_ft.columns:
				gene_prefix = col.split('.')[0].split('_')[0]
				if gene_prefix in all_panel_genes and gene_prefix not in panel_genes:
					continue  # gene belongs to ACCESS-146 expansion only — skip for XS1
				cols_to_keep.append(col)

			panel_ft = panel_ft[cols_to_keep]
			panel_ft = panel_ft.drop([c for c in panel_ft.columns if 'Unnamed' in c], axis=1)
			panel_file_path = f'{out_folder}access_genomic_ft{germ_label}_{panel_id}.csv'
			panel_ft.to_csv(panel_file_path)
			print(f'Saved {panel_id} feature table ({len(panel_ft)} samples, '
				  f'{len(panel_ft.columns)} features) → {panel_file_path}')

if __name__ == "__main__":
	main()






