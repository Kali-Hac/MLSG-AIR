import os
import matplotlib as mpl

# official
from openai import OpenAI
client = OpenAI(api_key="xxx", base_url="xxx")
import time

# mpl.use('Agg')
mpl.use('TkAgg')
import matplotlib.pyplot as plt
# plt.style.use('default')
plt.style.use('Solarize_Light2')
import pandas as pd
import numpy as np
from sklearn import preprocessing
import copy
import time
clip_num = 10
overlap = 20
time_steps = 20


def extract_cycle(left_foot, right_foot):
	init_contact_f = terminal_stance_f = terminal_swing_f = -1
	foot_diff = left_foot - right_foot
	foot_diff = foot_diff.tolist()
	i = 0
	first_zero_ind = second_zero_ind = -1
	# print(foot_diff)
	cnt = 0
	cycle_arr = []
	pre_zero_ind = -1
	while i < len(foot_diff) - 1:
		if (foot_diff[i] < 0 and foot_diff[i + 1] > 0) or (foot_diff[i] > 0 and foot_diff[i + 1] < 0):
			if first_zero_ind == -1:
				first_zero_ind = i
			elif second_zero_ind == -1:
				second_zero_ind = i
			else:
				pre_zero_ind = first_zero_ind
				first_zero_ind = second_zero_ind
				second_zero_ind = i
				# print(first_zero_ind, second_zero_ind)
			if first_zero_ind != -1 and second_zero_ind != -1:
				min_foot_dis = min(foot_diff[first_zero_ind:second_zero_ind])
				max_foot_dis = max(foot_diff[first_zero_ind:second_zero_ind])
				max_foot_dis = max(abs(min_foot_dis), abs(max_foot_dis))
				try:
					max_ind = foot_diff.index(max_foot_dis, first_zero_ind, second_zero_ind)
				except:
					max_ind = foot_diff.index(-max_foot_dis, first_zero_ind, second_zero_ind)
				# print(max_ind)
				if init_contact_f == -1:
					init_contact_f = max_ind
				elif terminal_stance_f == -1:
					terminal_stance_f = max_ind
				elif terminal_swing_f == -1:
					terminal_swing_f = max_ind
					# print(init_contact_f, terminal_stance_f, terminal_swing_f)
					cycle_arr.append([init_contact_f, pre_zero_ind, terminal_stance_f, first_zero_ind, terminal_swing_f])
				else:
					init_contact_f = terminal_swing_f
					terminal_stance_f = max_ind
					terminal_swing_f = -1
		i += 1
	return cycle_arr


def cal_features_ave(X, Y, Z):
	f = []
	# 2014
	for i in range(X.shape[0]):
		ave_f = []
		eights = []
		nines = []
		for j in range(X.shape[1]):
			sub_f = []
			# head height
			h_1 = (2 * Y[i, j, 3] - Y[i, j, 15] - Y[i, j, 19]) / 2
			# neck height
			h_2 = (2 * Y[i, j, 2] - Y[i, j, 15] - Y[i, j, 19]) / 2
			sub_f.append(h_1)
			sub_f.append(h_2)
			for a, b in [[4, 2], [8, 2], [1, 8], [8, 10], [4, 6], [16, 17], [13, 12], [2, 1], [16, 12]]:
				sub_f.append(np.sqrt((X[i, j, a] - X[i, j, b]) ** 2 + (Y[i, j, a] - Y[i, j, b]) ** 2 + (
							Z[i, j, a] - Z[i, j, b]) ** 2))
			eights.append(np.sqrt((X[i, j, 16] - X[i, j, 17]) ** 2 + (Y[i, j, 16] - Y[i, j, 17]) ** 2 + (
						Z[i, j, 16] - Z[i, j, 17]) ** 2))
			nines.append(np.sqrt((X[i, j, 13] - X[i, j, 12]) ** 2 + (Y[i, j, 13] - Y[i, j, 12]) ** 2 + (
						Z[i, j, 13] - Z[i, j, 12]) ** 2))
			ratio_1 = np.sqrt(
				(X[i, j, 2] - X[i, j, 1]) ** 2 + (Y[i, j, 2] - Y[i, j, 1]) ** 2 + (Z[i, j, 2] - Z[i, j, 1]) ** 2) / \
					  max(np.sqrt((X[i, j, 16] - X[i, j, 17]) ** 2 + (Y[i, j, 16] - Y[i, j, 17]) ** 2 + (
								  Z[i, j, 16] - Z[i, j, 17]) ** 2), 0.1)
			ratio_2 = np.sqrt(
				(X[i, j, 2] - X[i, j, 1]) ** 2 + (Y[i, j, 2] - Y[i, j, 1]) ** 2 + (Z[i, j, 2] - Z[i, j, 1]) ** 2) / \
					  max(np.sqrt((X[i, j, 13] - X[i, j, 12]) ** 2 + (Y[i, j, 13] - Y[i, j, 12]) ** 2 + (
								  Z[i, j, 13] - Z[i, j, 12]) ** 2), 0.1)
			sub_f.append(ratio_1)
			sub_f.append(ratio_2)
			ave_f.append(sub_f)
		ave_f = np.array(ave_f)
		# print (ave_f.shape)
		ave_f = np.mean(ave_f, axis=0)
		# print(ave_f.shape)
		# exit(1)
		ave_f = ave_f.tolist()
		f.append(ave_f)

	# 2019
	ff = []
	for i in range(X.shape[0]):
		ave_f = []
		for j in range(X.shape[1]):
			sub_ff = []
			for a, b in [[3, 2], [1, 2], [1, 0], [8, 2], [8, 9], [9, 10], [2, 4], [4, 5], [5, 6],
						 [16, 0], [16, 17], [17, 19], [12, 0], [12, 13], [13, 15]]:
				sub_ff.append(np.sqrt((X[i, j, a] - X[i, j, b]) ** 2 + (Y[i, j, a] - Y[i, j, b]) ** 2 + (
							Z[i, j, a] - Z[i, j, b]) ** 2))
			h = h_1 = (2 * Y[i, j, 3] - Y[i, j, 15] - Y[i, j, 19]) / 2
			sub_ff.append(h)
			ave_f.append(sub_ff)
		ave_f = np.array(ave_f)
		ave_f = np.mean(ave_f, axis=0)
		ave_f = ave_f.tolist()
		ff.append(ave_f)
	f = np.array(f)
	ff = np.array(ff)
	# print(f.shape)
	# print(ff.shape)
	# exit()
	return f, ff

# PoseGait
def cal_4_features(X, Y, Z):
	# Kinect 1: J=20
	f_joints = [3, 2, 8, 9, 10, 4, 5, 6, 16, 17, 18, 12, 13, 14]
	# Kinect 2: J=25
	# f_joints = [3, 2, 8, 9, 10, 4, 5, 6, 16, 17, 18, 12, 13, 14]
	X = X[:, f_joints]
	Y = Y[:, f_joints]
	Z = Z[:, f_joints]
	n_X = np.reshape(X, [X.shape[0], 14, 1])
	n_Y = np.reshape(Y, [Y.shape[0], 14, 1])
	n_Z = np.reshape(Z, [Z.shape[0], 14, 1])
	f_f = np.concatenate((n_X, n_Y, n_Z), axis=-1)
	f_f = np.reshape(f_f, [-1, 42])
	# print(X.shape, Y.shape, Z.shape)
	# print(f_f.shape)
	# print(f_f[:3])
	s_f = []
	t_f = []
	ff_f = []
	for i in range(X.shape[0]):
		sub_s_f = []
		sub_t_f = []
		for a, b in [[1, 0], [1, 2], [2, 3], [3, 4], [1, 5], [5, 6], [6, 7], [1, 8], [8, 9],
					 [9, 10], [1, 11], [11, 12], [12, 13]]:
			if Z[i, a] == Z[i, b]:
				alpha = np.pi / 2
			else:
				alpha = np.arctan((X[i, a] - X[i, b]) / (Z[i, a] - Z[i, b]))
			if Z[i, a] == Z[i, b] and X[i, a] == X[i, b]:
				beta = np.pi / 2
			else:
				beta = np.arctan((Y[i, a] - Y[i, b]) / (np.sqrt((Z[i, a] - Z[i, b]) ** 2 + (X[i, a] - X[i, b]) ** 2)))
			sub_s_f.append(alpha)
			sub_s_f.append(beta)
			sub_t_f.append(np.sqrt((X[i, a] - X[i, b]) ** 2 + (Y[i, a] - Y[i, b]) ** 2 + (Z[i, a] - Z[i, b]) ** 2))
		s_f.append(sub_s_f)
		t_f.append(sub_t_f)
	f_f = f_f.reshape([1, -1, 42])
	for i in range(f_f.shape[0]):
		sub_ff_f = []
		for j in range(f_f.shape[1]):
			if j == 0:
				sub_ff_f.append([0] * 42)
			else:
				temp = (f_f[i, j, :] - f_f[i, j - 1, :]).tolist()
				sub_ff_f.append(temp)
		# print(sub_ff_f)
		ff_f.append(sub_ff_f)
	s_f = np.array(s_f)
	t_f = np.array(t_f)
	ff_f = np.array(ff_f)
	# print(f_f.shape)
	# print(s_f.shape)
	# print(t_f.shape)
	# print(ff_f.shape)
	f_f = np.reshape(f_f, [-1, f_f.shape[2]])
	s_f = np.reshape(s_f, [-1, s_f.shape[1]])
	t_f = np.reshape(t_f, [-1, t_f.shape[1]])
	ff_f = np.reshape(ff_f, [-1, ff_f.shape[2]])
	# 42
	# print(f_f.shape)
	# 26
	# print(s_f.shape)
	# 13
	# print(t_f.shape)
	# 42
	# print(ff_f.shape)
	final_f = np.concatenate((f_f, s_f, t_f, ff_f), axis=-1)
	ST_f = np.concatenate((s_f, t_f, ff_f), axis=-1)
	# print(final_f.shape)
	return f_f, s_f, t_f, ff_f, final_f, ST_f


def process_dataset_KS20_cycle_turns(save_dir, fr=10):
	global overlap, time_steps, client
	try:
		os.mkdir('Datasets/KS20/')
	except:
		pass
	save_dir = 'Datasets/KS20/' + save_dir
	try:
		os.mkdir(save_dir)
	except:
		pass
	overlap = fr
	time_steps = fr
	a = 'KS20/'
	label = []
	X = []
	Y = []
	Z = []
	training_views = []
	label_gallery = []
	X_gallery = []
	Y_gallery = []
	Z_gallery = []
	label_probe = []
	X_probe = []
	Y_probe = []
	Z_probe = []
	views = ['frontal', 'left_diagonal', 'left_lateral', 'right_diagonal', 'right_lateral']
	view_angles = [90, 30, 0, 130, 180]
	settings = ['gc1', 'gc2', 'gc3']
	# bodies = ['1','2','3','4','7','8','9','11','12','13',
	#          '14','15','16', '17', '19', '20', '21', '22', '23', '24']
	# corresponeding testing views
	gallery_views = []
	probe_views = []
	skeleton_num = 0
	# Take turns
	turns_cnt = 0
	for i in range(20):
		# gallery_num, probe_num = np.random.choice(3, 2, replace=False)
		# random_num = np.random.randint(0, 3)
		# test_views.append(settings[random_num])
		gallery_num, probe_num = turns_cnt % 3, (turns_cnt + 1) % 3
		gallery_views.append(settings[gallery_num])
		probe_views.append(settings[probe_num])
		turns_cnt += 1
	for view_ind, view in enumerate(views):
		p_dir = os.listdir(a + view)
		current_num = -1
		p_dir = sorted(p_dir)
		# print(p_dir)
		# exit()
		for p in p_dir:
			# print(p)
			# if 'ren.py' in p:
			# 	continue
			p_num = int(p.split('_')[1].split('body')[1])
			if 1 <= p_num <= 4:
				p_num -= 1
			elif 7 <= p_num <= 9:
				p_num -= 3
			elif 11 <= p_num <= 17:
				p_num -= 4
			elif 19 <= p_num <= 24:
				p_num -= 5
			print('Process ID: %d | Gallery Seq: %s | Probe Seq: %s | Train Seq: Others' % (p_num, gallery_views[current_num], probe_views[current_num]))
			current_setting = p.split('_')[0]
			# 6 not in train or probe
			# if p_num == 6:
			# 	print()
			# 	print(current_setting)
			if current_num != p_num:
				# print(current_num, p_num, current_setting)
				if current_num != -1:
					if current_setting == gallery_views[current_num]:
						# print('gallery', current_setting)
						X_gallery.append(x)
						Y_gallery.append(y)
						Z_gallery.append(z)
						label_gallery.append(current_num)
					elif current_setting == probe_views[current_num]:
						# print('probe', current_setting)
						X_probe.append(x)
						Y_probe.append(y)
						Z_probe.append(z)
						label_probe.append(current_num)
					else:
						# print('train', current_setting)
						X.append(x)
						Y.append(y)
						Z.append(z)
						# print(current_num)
						label.append(current_num)
						training_views.append(view_angles[view_ind])
				current_num = p_num
				x = []
				y = []
				z = []
			timestamp = int(p.split('_')[2])
			with open(a + view + '/' + p, 'r') as f:
				skeleton_num += 1
				lines = f.readlines()
				cnt = 0
				x_t = []
				y_t = []
				z_t = []
				for i in range(25):
					coor_x, coor_y, coor_z = \
						float(lines[i].split(',')[1]), float(lines[i].split(',')[2]), float(lines[i].split(',')[3])
					x_t.append(coor_x)
					y_t.append(coor_y)
					z_t.append(coor_z)
				cnt += 1
			x.append(x_t)
			y.append(y_t)
			z.append(z_t)
	# print(skeleton_num)
	# exit(1)
	def get_npy_data(save_dir, X, Y ,Z, label, type):
		print('Process %s data' % type)
		x_source = []
		y_source = []
		z_source = []
		# x_target = []
		# y_target = []
		# z_target = []
		frames_cnt = 0
		ids = {}
		frame_id = []
		seq_ids = []
		for s in range(0, time_steps):
			for index, xx_row in enumerate(X):
				# for frame in x_row:
				# 	for i in range(1, 25):
				# 		frame[i] -= frame[0]
				x_row = copy.deepcopy(xx_row[s:])
				if type=='Train':
					t = [x_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(x_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [x_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(x_row) // overlap)]
				else:
					continue
				person = label[index]
				if person not in ids.keys():
					ids[person] = []
				if len(t) > 0:
					ids[person].extend([i + frames_cnt for i in range(len(t))])
					seq_ids.extend([index for i in range(len(t))])
				frame_id.extend([person for i in range(len(t))])
				frames_cnt += len(t)
				# rev_t = copy.deepcopy(t)
				# for k in rev_t:
				# 	k.reverse()
				if len(t) > 0:
					t = sum(t, [])
					x_source.extend(t)
				# 	rev_t = sum(rev_t, [])
				# 	x_target.extend(rev_t)
			for index, yy_row in enumerate(Y):
				# for frame in y_row:
				# 	for i in range(1, 25):
				# 		frame[i] -= frame[0]
				y_row = yy_row[s:]
				if type == 'Train':
					t = [y_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(y_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [y_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(y_row) // overlap)]
				else:
					continue
				# rev_t = copy.deepcopy(t)
				# for k in rev_t:
				# 	k.reverse()
				if len(t) > 0:
					t = sum(t, [])
					y_source.extend(t)
				# 	rev_t = sum(rev_t, [])
				# 	y_target.extend(rev_t)
			for index, zz_row in enumerate(Z):
				# for frame in z_row:
				# 	for i in range(1, 25):
				# 		frame[i] -= frame[0]
				z_row = zz_row[s:]
				if type == 'Train':
					t = [z_row[(i * overlap // 2): (i * overlap // 2 + overlap)] for i in
					     range((len(z_row) - overlap) // (overlap // 2) + 1)]
				elif s==0:
					t = [z_row[(i * overlap): (i * overlap + overlap)] for i in
					     range(len(z_row) // overlap)]
				else:
					continue
				# rev_t = copy.deepcopy(t)
				# for k in rev_t:
				# 	k.reverse()
				if len(t) > 0:
					t = sum(t, [])
					z_source.extend(t)
				# 	rev_t = sum(rev_t, [])
				# 	z_target.extend(rev_t)
		x_source = np.array(x_source)
		y_source = np.array(y_source)
		z_source = np.array(z_source)
		# x_target = np.array(x_target)
		# y_target = np.array(y_target)
		# z_target = np.array(z_target)
		# x_data -= x_data[:, 0]
		# y_data -= y_data[:, 0]
		# z_data -= z_data[:, 0]
		# assert len(x) == len(y) and len(y) == len(z)
		# for i in range(0, 20):
		# 	if i not in ids.keys():
		# 		print('lack: ', type, i)
		if type == 'Train':
			save_dir += 'train_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			# permutation = np.random.permutation(x_source.shape[0])
			# x_source = x_source[permutation,]
			# y_source = y_source[permutation,]
			# z_source = z_source[permutation,]
			# x_target = x_target[permutation,]
			# y_target = y_target[permutation,]
			# z_target = z_target[permutation,]
			# ids = ids[permutation,]
			# frame_id = frame_id[permutation,]
			np.save(save_dir + 'source_x_KS20_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 'source_y_KS20_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 'source_z_KS20_' + str(fr) + '.npy', z_source)
			# np.save(save_dir + 'target_x_IAS_' + str(fr) + '.npy', x_target)
			# np.save(save_dir + 'target_y_IAS_' + str(fr) + '.npy', y_target)
			# np.save(save_dir + 'target_z_IAS_' + str(fr) + '.npy', z_target)
			np.save(save_dir + 'ids_KS20_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KS20_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KS20_' + str(fr) + '.npy', seq_ids)
			print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids))
		else:
			save_dir += 'test_npy_data/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			save_dir += type + '/'
			try:
				os.mkdir(save_dir)
			except:
				pass
			# permutation = np.random.permutation(x_source.shape[0])
			# x_source = x_source[permutation,]
			# y_source = y_source[permutation,]
			# z_source = z_source[permutation,]
			# x_target = x_target[permutation,]
			# y_target = y_target[permutation,]
			# z_target = z_target[permutation,]
			# ids = ids[permutation,]
			# frame_id = frame_id[permutation,]
			np.save(save_dir + 't_source_x_KS20_' + str(fr) + '.npy', x_source)
			np.save(save_dir + 't_source_y_KS20_' + str(fr) + '.npy', y_source)
			np.save(save_dir + 't_source_z_KS20_' + str(fr) + '.npy', z_source)
			# np.save(save_dir + 't_target_x_IAS-A_' + str(fr) + '.npy', x_target)
			# np.save(save_dir + 't_target_y_IAS-A_' + str(fr) + '.npy', y_target)
			# np.save(save_dir + 't_target_z_IAS-A_' + str(fr) + '.npy', z_target)
			np.save(save_dir + 'ids_KS20_' + str(fr) + '.npy', ids)
			np.save(save_dir + 'frame_id_KS20_' + str(fr) + '.npy', frame_id)
			np.save(save_dir + 'seq_id_KS20_' + str(fr) + '.npy', seq_ids)
			print(x_source.shape, y_source.shape, z_source.shape, len(ids), len(frame_id), len(seq_ids))
			# print(seq_ids)
	# print(label)
	# exit()

	get_npy_data(save_dir, X, Y, Z, label, type='Train')
	get_npy_data(save_dir, X_gallery, Y_gallery, Z_gallery, label_gallery, type='gallery')
	get_npy_data(save_dir, X_probe, Y_probe, Z_probe, label_probe, type='probe')
	# print(np.array(X).shape, np.array(label).shape)
	#
	# exit()



	if type == "deepseek-ai/DeepSeek-V3":
		name = 'DeepSeek-V3'
	elif type == "deepseek-ai/DeepSeek-R1":
		name = 'DeepSeek-R1'
	elif type == 'Qwen/Qwen3-32B':
		name = 'Qwen3-32B'
	elif type == 'Qwen/Qwen3-235B-A22B':
		name = 'Qwen3-235B'
	elif type == 'gpt-4.1':
		client = OpenAI(api_key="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")
		name = type
	elif type == 'Gemini-2.5-pro':
		# 'AIzaSyCIQvsFSgupGlpmz14aU-cikqfzXdHOnwk'
		name = 'gemini-2.5-pro-preview-03-25'
		from google import genai

		client = genai.Client(api_key="AIzaSyCIQvsFSgupGlpmz14aU-cikqfzXdHOnwk")
		# response = client.models.generate_content(
		# 	model="gemini-2.0-flash", contents="Explain how AI works in a few words"
		# )
		# print(response.text)


	# query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
	#         "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
	#         "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
	#         "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
	#         "\n\nI will give X, Y, Z positions (frame number * joint number) separately as follows. Please 1. shortly summarize the key gait attributes based on these positions, " \
	#         "2. describe in very short how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle, " \
	#         "3. separate the gait into three phases (i.e., start, middle, end), and describe in very short how a person does such gait." \
	# 		" \n\n"
	if question_num == 1:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately, and also provide SEVEN manually computed skeleton/gait attributes (ground-truth attributes) as follows. "\
				 " Please shortly summarize the key gait attributes based on these positions." \
				" \n\n"
	elif question_num == 2:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately, and also provide SEVEN manually computed skeleton/gait attributes (ground-truth attributes) as follows. "\
				 "Please describe shortly how each body part (i.e., ‘head’, ‘hands’, ‘torso’, and ‘legs’)  moves in this gait cycle." \
				" \n\n"
	elif question_num == 22:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
		        "I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
		        "'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
		        "'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
		        "\n\nI will give X, Y, Z positions (frame number * joint number) separately, and also provide SEVEN manually computed skeleton/gait attributes (ground-truth attributes) as follows. "\
				 " Please describe shortly how each body part (i.e., ‘head’, ‘left hand’, 'right hand', ‘torso’, ‘left leg’, and 'right leg')  moves in this gait cycle." \
				" \n\n"
	elif question_num == 3:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately, and also provide SEVEN manually computed skeleton/gait attributes (ground-truth attributes) as follows. "\
				 "Please separate the gait into three phases (i.e., start, middle, end), and describe shortly how a person does such gait." \
				" \n\n"
	elif question_num == 33:
		query = "Given a gait cycle, represented by a sequence of 3D skeletons with 25 joints' 3D positions (frame frequency: 25 Hz/s), please extract the key gait attributes. " \
				"I will first introduce the indices are: 'SpineBase 0', 'SpineMid 1', 'Neck 2', 'Head 3', 'LeftShoulder 4', 'LeftElbow 5', 'LeftWrist 6', 'LeftHand 7', " \
				"'RightShoulder 8', 'RightElbow 9', 'RightWrist 10', 'RightHand 11', 'LeftHip 12', 'LeftKnee 13', 'LeftAnkle 14', 'LeftFoot 15', 'RightHip 16', 'RightKnee 17', " \
				"'RightAnkle 18', 'RightFoot 19', 'SpineShoulder 20', 'LeftHandTip 21', 'LeftThumb 22', 'RightHandTip 23', 'RightThumb 24' " \
				"\n\nI will give X, Y, Z positions (frame number * joint number) separately, and also provide SEVEN manually computed skeleton/gait attributes (ground-truth attributes) as follows.  "\
				 "Please separate the gait into three phases (i.e., start, stance phase, swing phase, end), and describe shortly how a person does such gait." \
				" \n\n"


	person_gait_sets_prompt = {}
	person_gait_sets_answer = {}
	person_gait_sets_reasoning = {}
	person_gait_sets_prompt_list = []
	person_gait_sets_answer_list = []
	person_gait_sets_reasoning_list = []

	total_num = len(X)
	for index, xx_row in enumerate(X):
		print('%d / %d, Label: %d' % (index, total_num, label[index]))
		if label[index] not in person_gait_sets_prompt.keys():
			person_gait_sets_prompt[label[index]] = []
			person_gait_sets_answer[label[index]] = []
			person_gait_sets_reasoning[label[index]] = []
		pos_str = query
		# print(label[index])
		# print(np.array(xx_row).shape)
		pos_str += 'X positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		# print('X positions; Shape: %s\n' % str(np.array(xx_row).shape))
		# print(xx_row)
		pos_str += '\n' + str(xx_row) + '\n\n'
		# print('\n\n')
		# print('Y positions; Shape: %s\n' % str(np.array(xx_row).shape))
		# print(Y[index])
		# print('\n\n')
		# print('Z positions; Shape: %s\n' % str(np.array(xx_row).shape))
		# print(Z[index])
		# print(np.array(xx_row).shape)
		pos_str += 'Y positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		pos_str += '\n' + str(Y[index]) + '\n\n'
		pos_str += 'Z positions (Shape: %s):\n' % str(np.array(xx_row).shape)
		pos_str += '\n' + str(Z[index]) + "\n\n"

		Cadence = round(2 / (len(xx_row) * 1 / 30), 2)
		# Step Height
		Step_Height = round((max(np.array(Y[index])[:, 0]) - min(np.array(Y[index])[:, 0])), 2)
		# Stride Length
		# print(xx_row[:][14])
		# for t_i in range(len(xx_row[:][14])):
		# 	print(xx_row[t_i][14])
		# exit()
		# horizonal_span_1 = np.max(xx_row[:][14]) - np.min(xx_row[:][14])
		# vertical_span_1 = np.max(Z[index][:][14]) - np.min(Z[index][:][14])
		# horizonal_span_2 = np.max(xx_row[:][18]) - np.min(xx_row[:][18])
		# vertical_span_2 = np.max(Z[index][:][18]) - np.min(Z[index][:][18])
		#
		# print(horizonal_span_1, vertical_span_1, horizonal_span_2, vertical_span_2)

		xx_row_array = np.array(xx_row)
		zz_row_array = np.array(Z[index])

		horizonal_span_1 = np.max(xx_row_array[:, 14]) - np.min(xx_row_array[:, 14])
		vertical_span_1 = np.max(zz_row_array[:, 14]) - np.min(zz_row_array[:, 14])
		horizonal_span_2 = np.max(xx_row_array[:, 18]) - np.min(xx_row_array[:, 18])
		vertical_span_2 = np.max(zz_row_array[:, 18]) - np.min(zz_row_array[:, 18])

		# print(horizonal_span_1, vertical_span_1, horizonal_span_2, vertical_span_2)

		# exit()

		# print(horizonal_span_1, vertical_span_1, horizonal_span_2, vertical_span_2)
		# print(training_views[index])
		if training_views[index] == 0 or training_views[index] == 180:
			Stride_Length = max(horizonal_span_1, horizonal_span_2)
		elif training_views[index] == 90:
			Stride_Length = max(vertical_span_1, vertical_span_2)
		elif training_views[index] == 30:
			# print(horizonal_span_1 / np.cos(np.radians(30)), horizonal_span_2 / np.cos(np.radians(30)))
			# print(vertical_span_1 / np.sin(np.radians(30)), vertical_span_2 / np.sin(np.radians(30)))
			Stride_Length_1 = max(horizonal_span_1 / np.cos(np.radians(30)), horizonal_span_2 / np.cos(np.radians(30)))
			Stride_Length_2 = max(vertical_span_1 / np.sin(np.radians(30)), vertical_span_2 / np.sin(np.radians(30)))
			Stride_Length = max(Stride_Length_1, Stride_Length_2)
		elif training_views[index] == 130:
			# print(horizonal_span_1 / np.cos(np.radians(50)), horizonal_span_2 / np.cos(np.radians(50)))
			# print(vertical_span_1 / np.sin(np.radians(50)), vertical_span_2 / np.sin(np.radians(50)))
			# exit()
			Stride_Length_1 = max(horizonal_span_1 / np.cos(np.radians(50)), horizonal_span_2 / np.cos(np.radians(50)))
			Stride_Length_2 = max(vertical_span_1 / np.sin(np.radians(50)), vertical_span_2 / np.sin(np.radians(50)))
			Stride_Length = max(Stride_Length_1, Stride_Length_2)

		# print('View:', training_views[index],  'Cadence: ', Cadence, 'Stride_Length: ', Stride_Length, 'Step_Height: ', Step_Height)

		# print(np.array(X[index]).shape)
		# exit()
		# frames * 25
		X_seq, Y_seq, Z_seq, = np.array(X[index]), np.array(Y[index]), np.array(Z[index])

		D_13, D_16 = cal_features_ave(X_seq.reshape([-1, 1, 25]), Y_seq.reshape([-1, 1, 25]),
									  Z_seq.reshape([-1, 1, 25]))
		f_f, s_f, t_f, ff_f, final_f, ST_f = cal_4_features(X_seq, Y_seq, Z_seq)

		# 1. 3D Pose Features (frames * 14*3=42)
		# Totally 14 joints: Head, Neck, RShoulder, RElbow, RWrist, LShoulder, LElbow, LWrist, RHip, RKnee, Rankle, LHip, LKnee and LAnkle
		# The position of Nose, Reye, LEye, Rear and Lear are averaged as the position of Head

		# 2. Important Joint Angles (frames * 26)
		# angle_1 = arctan((y_i-y_j)/(x_i-x_j)) if x_i ≠ x_j otherwise = Π/2
		# angle_2 = arctan((z_i-z_j)/sqrt((x_i-x_j)**2+(y_i-y_j)**2)) if (x_i-x_j)**2 + (y_i-y_j)**2 ≠ 0 otherwise = Π/2
		# (i, j) ∈ {(1, 0), (1,2), (2,3), (3,4), (1,5), (5,6), (6,7), (1,8), (8,9), (9,10), (1,11), (11,12), (12, 13)}
		# So totally 2 * 13 = 26 angles

		# 3. Limb Length (frames * 13)
		# the distance between the i-th joint and j-th joint
		# (i, j) ∈ {(1, 0), (1,2), (2,3), (3,4), (1,5), (5,6), (6,7), (1,8), (8,9), (9,10), (1,11), (11,12), (12, 13)}
		# So totally 13 limb lengths

		# 4. Joint motion (frames * 42)
		# the differencce between two adjancent skeleton frames (current frame and the previous frame), each frame has 14 joints
		# So totally 14 * 3 = 42 values
		# Note that the first frame has no previous frame, so we use the first frame as the first difference

		# 5. 16 Euclidean distances between different joints
		# s1 – Head to shoulder center
		# s2 – Spine to shoulder center
		# s3 – Spine to hip center
		# s4 – Right shoulder to shoulder center
		# s5 – Right shoulder to right elbow
		# s6 – Right elbow to right wrist
		# s7 – Shoulder center to left shoulder
		# s8 – Left shoulder to left elbow
		# s9 – Left elbow to left wrist
		# s10 – Right hip to hip center
		# s11 – Right hip to right knee
		# s12 – Right knee to right foot
		# s13 – Left hip to hip center
		# s14 – Left hip to left knee
		# s15 – Left knee to left foot
		# s16 – Heigh

		# 6. 13 Euclidean distances between different joints
		# (a) head height,
		# (b) neck height,
		# (c) neck to left shoulder distance,
		# (d) neck to right shoulder distance,
		# (e) torso to right shoulder distance,
		# (f) right arm length,
		# (g) left arm length,
		# (h) right upper leg length,
		# (i) left upper leg length,
		# (j) torso length,
		# (k) right hip to left hip distance,
		# (l) ratio between torso length and right upper leg length (j/h),
		# (m) ratio between torso length and left upper leg length (j/i)

		# print(D_13.shape, D_16.shape, f_f.shape, s_f.shape, t_f.shape, ff_f.shape, final_f.shape, ST_f.shape)
		# exit()
		# continue

		# D_13, D_16 = cal_features_ave(X_seq.reshape([-1, 1, 25]), Y_seq.reshape([-1, 1, 25]),
		# 							  Z_seq.reshape([-1, 1, 25]))
		# f_f, s_f, t_f, ff_f, final_f, ST_f = cal_4_features(X_seq, Y_seq, Z_seq)
		# print('View:', training_views[index], 'Cadence: ', Cadence, 'Stride_Length: ', Stride_Length, 'Step_Height: ',
		# 	  Step_Height)
		pos_str += '''
						1. Key Gait Attributes:
						Cadence: %f,  Stride_Length: %f, Step_Height: %f, Sensor View: %d\n\n
						''' % (Cadence, Stride_Length, Step_Height, training_views[index])

		pos_str += '''
				2. 3D Pose Features (frames * 14*3=42) (following the work "A model-based gait recognition method with body pose and human prior knowledge"):
				Totally 14 joints: Head, Neck, RShoulder, RElbow, RWrist, LShoulder, LElbow, LWrist, RHip, RKnee, Rankle, LHip, LKnee and LAnkle
				The position of Nose, Reye, LEye, Rear and Lear are averaged as the position of Head\n\n
				'''
		pos_str += str(f_f) + '\n\n'

		pos_str += '''
						3. Important Joint Angles (frames * 26) (following the work "A model-based gait recognition method with body pose and human prior knowledge"):
						angle_1 = arctan((y_i-y_j)/(x_i-x_j)) if x_i ≠ x_j otherwise = Π/2
						angle_2 = arctan((z_i-z_j)/sqrt((x_i-x_j)**2+(y_i-y_j)**2)) if (x_i-x_j)**2 + (y_i-y_j)**2 ≠ 0 otherwise = Π/2
						(i, j) ∈ {(1, 0), (1,2), (2,3), (3,4), (1,5), (5,6), (6,7), (1,8), (8,9), (9,10), (1,11), (11,12), (12, 13)}
						So totally 2 * 13 = 26 angles\n\n
						'''
		pos_str += str(s_f) + '\n\n'

		pos_str += '''
						4. Limb Length (frames * 13) (following the work "A model-based gait recognition method with body pose and human prior knowledge"):
						the distance between the i-th joint and j-th joint
						(i, j) ∈ {(1, 0), (1,2), (2,3), (3,4), (1,5), (5,6), (6,7), (1,8), (8,9), (9,10), (1,11), (11,12), (12, 13)}
						So totally 13 limb lengths\n\n
						'''
		pos_str += str(t_f) + '\n\n'

		pos_str += '''
						5. Joint Motion (frames * 42) (following the work "A model-based gait recognition method with body pose and human prior knowledge"):
						the differencce between two adjancent skeleton frames (current frame and the previous frame), each frame has 14 joints
						So totally 14 * 3 = 42 values
						Note that the first frame has no previous frame, so we use the first frame as the first difference\n\n
						'''
		pos_str += str(ff_f) + '\n\n'

		pos_str += '''
								6. 16 Euclidean distances between different joints (following the work "Enhanced skeleton and face 3D data for person re-identification from depth cameras"):
								s1 – Head to shoulder center
								s2 – Spine to shoulder center
								s3 – Spine to hip center
								s4 – Right shoulder to shoulder center
								s5 – Right shoulder to right elbow
								s6 – Right elbow to right wrist
								s7 – Shoulder center to left shoulder
								s8 – Left shoulder to left elbow
								s9 – Left elbow to left wrist
								s10 – Right hip to hip center
								s11 – Right hip to right knee
								s12 – Right knee to right foot
								s13 – Left hip to hip center
								s14 – Left hip to left knee
								s15 – Left knee to left foot
								s16 – Heigh\n\n
						'''
		pos_str += str(D_16) + '\n\n'

		pos_str += '''
								7. 13 Euclidean distances between different joints (following the work "One-Shot Person Re-identification with a Consumer Depth Camera"):
								(a) head height,
								(b) neck height,
								(c) neck to left shoulder distance,
								(d) neck to right shoulder distance,
								(e) torso to right shoulder distance,
								(f) right arm length,
								(g) left arm length,
								(h) right upper leg length,
								(i) left upper leg length,
								(j) torso length,
								(k) right hip to left hip distance,
								(l) ratio between torso length and right upper leg length (j/h),
								(m) ratio between torso length and left upper leg length (j/i)\n\n
						'''
		pos_str += str(D_13) + '\n\n'

		pos_str += '''
		Constraints:
					- Please strictly use the above SEVEN skeleton/gait attributes as the evidence to perform evidence-based reasoning and generation of the answer. Do not compute new attributes from raw skeleton data unless necessary.
					- Please maximize the use of numerical values in the above evidence in the final answer.
					- Please maximize the number of used different attributes as the evidence.
					- The response should use the templates and exclude the text of the rules. Do not show "*within xxx characters*" in th response.
					- For the same question with different skeleton data, please keep a similar format of answers.
					- Please respond with strictly less than 250 characters (including spaces), and keep the important numbers/values/text as much as possible (e.g., remove '#', '*', '-', and other meaningless symbols).
		'''

		person_gait_sets_prompt[label[index]].append(pos_str)
		person_gait_sets_prompt_list.append(pos_str)

		if type != 'Gemini-2.5-pro':
			messages = [{"role": "user", "content": pos_str}]
			# type = 'deepseek-reasoner'
			solved_flag = False
			while True:
				if solved_flag == True:
					break
				try:
					response = client.chat.completions.create(
						# model="deepseek-reasoner",
						model=type,
						messages=messages
					)
					# if type == 'deepseek-reasoner':
					if type == "deepseek-ai/DeepSeek-R1":
						reasoning_content = response.choices[0].message.reasoning_content
						person_gait_sets_reasoning[label[index]].append(reasoning_content)
						person_gait_sets_reasoning_list.append(reasoning_content)
					content = response.choices[0].message.content
					solved_flag = True
				except Exception as e:
					print(e)
					# print('sleep and wait')
					time.sleep(10)
		elif type == 'Gemini-2.5-pro':
			solved_flag = False
			while True:
				if solved_flag == True:
					break
				try:
					response = client.models.generate_content(
						model=name, contents=pos_str
					)
					# print(response.text)
					content = response.text
					solved_flag = True
				except Exception as e:
					# print(e)
					# print('sleep and wait')
					time.sleep(10)

		person_gait_sets_answer[label[index]].append(content)
		person_gait_sets_answer_list.append(content)

		print(content)

	try:
		os.mkdir('./ques_' + str(question_num))
	except:
		pass
	np.save('ques_' + str(question_num) + '/KS20_prompt_dict_' + name + '_evid.npy', person_gait_sets_prompt)
	np.save('ques_' + str(question_num) + '/KS20_answer_dict_' + name + '_evid.npy', person_gait_sets_answer)

	np.save('ques_' + str(question_num) + '/KS20_prompt_list_' + name + '_evid.npy', person_gait_sets_prompt_list)
	np.save('ques_' + str(question_num) + '/KS20_answer_list_' + name + '_evid.npy', person_gait_sets_answer_list)

	# if type == 'deepseek-reasoner':
	if type == "deepseek-ai/DeepSeek-R1":
		np.save('ques_' + str(question_num) + '/KS20_reasoning_dict_' + name + '_evid.npy', person_gait_sets_reasoning)
		np.save('ques_' + str(question_num) + '/KS20_reasoning_list_' + name + '_evid.npy',
				person_gait_sets_reasoning_list)



if __name__ == '__main__':
	import sys
	dataset, type, question_num = sys.argv[1], sys.argv[2], int(sys.argv[3])
	# dataset, type, question_num = 'KS20', 'deepseek-ai/DeepSeek-V3', 1
	try:
		os.mkdir('Datasets')
	except:
		pass

	f = 12
	process_dataset_KS20_cycle_turns(str(f) + '/', f)

	exit()

