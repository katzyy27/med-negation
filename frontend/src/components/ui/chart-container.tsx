"use client"

import * as React from "react"
import { cn } from "@/lib/utils"
import {
  CartesianGrid,
  Legend,
  Line,
  XAxis,
  YAxis,
  Bar,
  Cell,
  ResponsiveContainer,
  Area,
  Tooltip,
} from "recharts"

export interface ChartContainerProps
  extends React.ComponentPropsWithoutRef<"div"> {}

const ChartContainer = React.forwardRef<HTMLDivElement, ChartContainerProps>(
  ({ className, ...props }, ref) => (
    <div
      ref={ref}
      className={cn("w-full h-full", className)}
      {...props}
    />
  )
)
ChartContainer.displayName = "ChartContainer"

export interface ChartStyleProps extends React.HTMLAttributes<SVGRectElement> {}

const ChartStyle = React.forwardRef<SVGRectElement, ChartStyleProps>(
  ({ className, ...props }, ref) => (
    <rect
      ref={ref}
      className={cn("stroke-slate-200", className)}
      {...props}
    />
  )
)
ChartStyle.displayName = "ChartStyle"

export { ChartContainer, ChartStyle }
export { CartesianGrid, Legend, Line, XAxis, YAxis, Bar, Cell, ResponsiveContainer, Area, Tooltip }