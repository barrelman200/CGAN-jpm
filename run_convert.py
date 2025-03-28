import argparse
import time
import pickle


#Custom imports from abides/worldagent
from scripts.ganworldagent.worldmodel_evaluation import load_real_and_gen
from scripts.ganworldagent import config # use config_goog files to quickly swap between stocks.
                                         # THIS ISN'T DESIGNED VERY WELL ^ BUT IT'LL DO FOR NOW. 
from scripts.ganworldagent.lobster_converted import replay_to_lobster, load_post, slice_data

def str2bool(v):
	if isinstance(v, bool):
		return v
	if v.lower() in ('yes', 'true', 't', 'y', '1'):
		return True
	elif v.lower() in ('no', 'false', 'f', 'n', '0'):
		return False
	else:
		raise argparse.ArgumentTypeError('Boolean value expected.')

def run_abides_to_lobster(args):
    world_agent_version = args.world_agent_version
    #dates and seeds to convert
    dates=config.NONTRAINING_DATES
    seeds = [394]*len(dates)
    print("Dates and seeds being converted are:")
    print(dates,seeds)
    dates_and_seeds = list(zip(dates,seeds)) #[(dates[0], seeds[0])]
    
    real_dict, fake_dict=load_real_and_gen(
            dates_and_seeds,
            worldagent_version=world_agent_version,
            gan_model_epoch=args.checkpoint_number,
            real_path=f'{args.data_dir}/converted/',
            synthetic_path=f'{args.data_dir}/generated',
            ticker=args.stock
        )
    
    for date,seed in dates_and_seeds:
        msgs_f,book_f=replay_to_lobster(fake_dict,
                    date,
                    save_csv=True,
                    save_path=args.save_dir,
                    ticker=args.stock,
                    datatype=f'fake_ep{args.checkpoint_number}')#'real'
        
        msgs_r,book_r=replay_to_lobster(real_dict,
                    date,
                    save_csv=True,
                    save_path=args.save_dir,
                    ticker=args.stock,
                    datatype='real')#'real'
        
        if args.run_slice_for_benchmark:
            real=load_post(date,
                load_path=args.save_dir,
                ticker=args.stock,
                datatype='real',
                save_levels=10)

            gen=load_post(date,
                load_path=args.save_dir,
                ticker=args.stock,
                datatype=f'fake_ep{args.checkpoint_number}',
                save_levels=10)
            
            slice_data(gen,real,date,
					   save_dir=f'/data1/sascha/data/{args.stock}/benchmark_data/evalsequences/coletta/{args.model_name}',
					   ticker=args.stock,
					   start_intervals_s=args.slice_intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", type=str,default="GOOG")
    parser.add_argument("--data_dir", default="/data1/sascha/data/INTC/model_data/coletta", type=str)
    parser.add_argument("--save_dir", type=str,default="/data1/sascha/data/INTC/model_data/coletta/generated_lobster")
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--checkpoint_number",type=int, default=39)
    parser.add_argument("--trained_model_dir",default="/data1/sascha/abides-worldmodel-private/trained_models", type=str)
    parser.add_argument("--world_agent_version", type=str,default="gan-v2_41")
    parser.add_argument("--run_slice_for_benchmark", type=str2bool, default=True)
    parser.add_argument("--slice_intervals",type=int,default=60,help="Interval in seconds at which to slice daily data.")

    args = parser.parse_args()



    t0=time.time()
    run_abides_to_lobster(args)
    t1=time.time()
    print("Finished Run, time (s) is:", t1-t0)