interface PageHeaderProps {
  title: string;
  description: string;
  tag?: string;
}

export default function PageHeader({ title, description, tag }: PageHeaderProps) {
  return (
    <div className="mb-6">
      <div className="flex items-center gap-2 mb-1">
        <h1 className="text-xl sm:text-2xl font-bold text-[#182230] dark:text-[#EDEDED] tracking-tight font-sans">
          {title}
        </h1>
        {tag && (
          <span className="text-[10px] px-2 py-0.5 rounded-md bg-[#EEF2FF] dark:bg-[#262626] border border-[#E0E7FF] dark:border-[#737373] text-[#4F46E5] dark:text-[#EDEDED] font-medium">
            {tag}
          </span>
        )}
      </div>
      <p className="text-xs sm:text-sm text-[#667085] dark:text-[#A3A3A3] max-w-3xl leading-relaxed font-sans">
        {description}
      </p>
    </div>
  );
}
